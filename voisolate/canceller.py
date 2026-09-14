"""参照検索から減算までをまとめ、波形と処理区間を返す公開 API。"""

import errno
import os
import shutil
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any, Literal, Self

import numpy as np
import soundfile as sf

from voisolate.audio import Audio, AudioSource
from voisolate.filtering import ReferenceEstimate, ReferenceFilter
from voisolate.matching import Alignment, ReferenceCandidate, ReferenceIndex, WaveformAlignment


ALGORITHM_REVISION = '2026-09-14.20'


@dataclass(frozen=True, slots=True)
class ReferenceMatch:
    """
    同じ区間の候補として残す、参照ファイルごとの時間対応。
    """

    reference: str
    start_seconds: float
    rate_ratio: float


@dataclass(frozen=True, slots=True)
class Region:
    """
    検索した入力区間と、確認できた参照の対応および適用結果。
    """

    start_sample: int
    stop_sample: int
    status: Literal['applied', 'skipped']
    reason: str
    reference: str | None = None
    reference_start_seconds: float | None = None
    rate_ratio: float | None = None
    alternatives: tuple[ReferenceMatch, ...] = ()
    estimated_reference_energy_ratio: float | None = None
    applied_ranges: tuple[tuple[int, int], ...] = ()


@dataclass(slots=True)
class CancellationResult:
    """
    出力波形または保存先と、入力全体の処理結果。
    """

    sample_rate: int
    frames: int
    channels: int
    input_peak: float
    output_peak: float
    estimated_reference_energy_ratio: float | None
    elapsed_seconds: float
    regions: list[Region] = field(default_factory=list)
    algorithm_revision: str = ALGORITHM_REVISION
    filter_taps: int = 64
    audio: Audio | None = None
    output_path: Path | None = None

    def metadata(self) -> dict[str, Any]:
        """
        波形をコピーせず、JSON へ保存できる処理情報を返す。

        Returns:
            dict[str, Any]: サンプル数、ピーク、参照の対応、適用と見送りの情報
        """

        return {
            'sample_rate': self.sample_rate,
            'frames': self.frames,
            'channels': self.channels,
            'input_peak': self.input_peak,
            'output_peak': self.output_peak,
            'estimated_reference_energy_ratio': self.estimated_reference_energy_ratio,
            'elapsed_seconds': self.elapsed_seconds,
            'algorithm_revision': self.algorithm_revision,
            'filter_taps': self.filter_taps,
            'output_path': str(self.output_path) if self.output_path is not None else None,
            'regions': [asdict(region) for region in self.regions],
        }


class Canceller:
    """
    同じ参照の検索用特徴を再利用し、複数の入力から対応する成分を減算する。
    """

    def __init__(self, references: Sequence[str | Path] = (), *, filter_taps: int = 64) -> None:
        """
        参照音声を開き、対応の検証に使う短いフィルタの長さを設定する。

        フィルタの推定には、参照チャンネル数とタップ数の積を一辺とする正方行列を使います。
        長いフィルタではメモリ使用量が二乗で増え、処理時間も長くなるため、通常は既定値を使います。

        Args:
            references (Sequence[str | Path]): 検索対象の参照ファイル (空なら入力をそのまま返す)
            filter_taps (int): 対応の検証に使う、参照チャンネルごとの FIR 長 (既定は64タップ)
        """

        if filter_taps < 1 or filter_taps > 4096:
            raise ValueError('filter_taps must be between 1 and 4096.')
        # 参照ファイルと一時デコードをまとめて閉じ、開きかけの失敗でも回収する
        self._stack = ExitStack()
        try:
            self._references = [self._stack.enter_context(AudioSource(path)) for path in references]
        except BaseException:
            self._stack.close()
            raise
        # 検索用特徴は初回の処理で作り、同じインスタンスからの次の入力へ再利用する
        self._index: ReferenceIndex | None = None
        # 各入力窓の多入力フィルタへ同じ長さを渡し、候補間の比較条件を統一する
        self.filter_taps = filter_taps
        # close() 後の呼び出しでは、参照を再利用する前にエラーを返す
        self._is_closed = False

    def __enter__(self) -> Self:
        """
        with 文で参照音声の共有を開始する。

        Returns:
            Self: この Canceller
        """

        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        with 文を抜けるときに参照音声を閉じる。

        Args:
            exception_type (type[BaseException] | None): 発生した例外の型
            exception (BaseException | None): 発生した例外
            traceback (TracebackType | None): 例外のトレースバック
        """

        self.close()

    def close(self) -> None:
        """
        参照音声と検索用特徴を解放する。
        """

        self._stack.close()
        self._index = None
        self._is_closed = True

    def cancel(
        self, audio: Audio, sample_rate: int, *, progress: Callable[[int, int], None] | None = None
    ) -> CancellationResult:
        """
        NumPy 波形から参照成分を引き、同じ形状の出力を返す。

        Args:
            audio (Audio): float32 の波形 (1次元のモノラルか、サンプルとチャンネルの2次元配列)
            sample_rate (int): 入力のサンプルレート
            progress (Callable[[int, int], None] | None): 処理済みサンプル数と全サンプル数を受け取るコールバック

        Returns:
            CancellationResult: 出力波形と処理情報 (入力配列は変更しない)
        """

        with AudioSource(audio, sample_rate) as source:
            output = np.empty((source.frames, source.channels), dtype=np.float32)
            cursor = 0

            def collect(chunk: Audio) -> None:
                """
                出力区間を、元のサンプル位置へ格納する。

                Args:
                    chunk (Audio): 次に続く出力波形
                """

                nonlocal cursor
                output[cursor : cursor + len(chunk)] = chunk
                cursor += len(chunk)

            result = self._process(source, collect, progress)
        result.audio = output[:, 0] if audio.ndim == 1 else output
        return result

    def cancel_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        overwrite: bool = False,
        progress: Callable[[int, int], None] | None = None,
    ) -> CancellationResult:
        """
        音声ファイルを分割処理し、レートと長さを保った float32 WAV を保存する。

        Args:
            input_path (str | Path): 処理対象の音声
            output_path (str | Path): WAV の保存先
            overwrite (bool): 既存の出力ファイルを置き換えるか
            progress (Callable[[int, int], None] | None): 処理済みサンプル数と全サンプル数を受け取るコールバック

        Returns:
            CancellationResult: 保存先と処理情報 (波形は含めない)
        """

        input_path = Path(input_path).resolve()
        output_path = Path(output_path).resolve()
        protected_paths = [input_path, *(reference.path for reference in self._references)]
        if output_path in protected_paths or (
            output_path.exists()
            and any(path is not None and path.exists() and output_path.samefile(path) for path in protected_paths)
        ):
            raise ValueError('Output must differ from the input and reference files.')
        if output_path.suffix.lower() != '.wav':
            raise ValueError('Output must use the .wav extension for float32 WAV audio.')
        if output_path.exists() and overwrite is False:
            raise FileExistsError(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # 完成した出力だけを保存先へ反映し、処理途中で失敗した場合は元のファイルを保つ
        with (
            AudioSource(input_path) as source,
            TemporaryDirectory(prefix='.voisolate-', dir=output_path.parent) as temporary,
        ):
            temporary_path = Path(temporary) / 'output.wav'
            with sf.SoundFile(
                temporary_path,
                mode='w',
                samplerate=source.sample_rate,
                channels=source.channels,
                format='WAV',
                subtype='FLOAT',
            ) as output:
                result = self._process(source, output.write, progress)
            if overwrite:
                os.replace(temporary_path, output_path)
            else:
                # 同じ保存先が処理中に作られた場合も、既存ファイルを保持して失敗を返す
                try:
                    os.link(temporary_path, output_path)
                except OSError as exception:
                    if exception.errno not in (errno.EPERM, errno.ENOTSUP, errno.ENOSYS):
                        raise
                    # exFAT などハードリンクを使えない保存先では、排他作成したファイルへコピーする
                    with output_path.open('xb') as destination, temporary_path.open('rb') as completed:
                        try:
                            shutil.copyfileobj(completed, destination)
                        except BaseException:
                            # コピー中に失敗した場合は、自分が作成した不完全な出力だけを回収する
                            created_file = os.fstat(destination.fileno())
                            destination.close()
                            if output_path.exists() and os.path.samestat(created_file, output_path.stat()):
                                output_path.unlink()
                            raise
        result.output_path = output_path
        return result

    def _match_window(
        self, source: AudioSource, start: int, target: Audio, previous_region: Region | None = None
    ) -> tuple[ReferenceEstimate | None, Region]:
        """
        1つの入力窓から参照を探し、未使用区間で確認した減算量を返す。

        Args:
            source (AudioSource): 入力音声 (帯域特徴の区間読み出しに使う)
            start (int): 入力窓の先頭サンプル
            target (Audio): この窓の元波形
            previous_region (Region | None): 直近に対応が見つかった区間 (継続位置も検索候補へ含める)

        Returns:
            tuple[ReferenceEstimate | None, Region]: 減算する参照成分と、検索または見送りの記録
        """

        stop = start + len(target)
        estimate: ReferenceEstimate | None = None
        chosen: tuple[ReferenceCandidate, Alignment] | None = None
        alternatives: list[ReferenceMatch] = []
        reason = 'no_references' if self._index is None else 'no_reference_match'
        if self._index is not None:
            query = ReferenceIndex.extract(source, start / source.sample_rate, (stop - start) / source.sample_rate)
            candidates = self._index.search(query)
            # 追加された声が帯域特徴を覆っても、直近の時間対応から参照を探せるようにする
            ## 継続位置も波形で合わせ直し、短い編集によるずれと実際の対応消失を区別する
            if (
                previous_region is not None
                and previous_region.reference is not None
                and previous_region.reference_start_seconds is not None
            ):
                reference_index = next(
                    index
                    for index, reference in enumerate(self._references)
                    if str(reference.path) == previous_region.reference
                )
                ratio = previous_region.rate_ratio if previous_region.rate_ratio is not None else 1.0
                expected_start = (
                    previous_region.reference_start_seconds
                    + (start - previous_region.start_sample) / source.sample_rate * ratio
                )
                candidates.insert(0, ReferenceCandidate(reference_index, expected_start, 1.0))
            checked_alignments: list[tuple[int, Alignment]] = []
            for candidate in candidates:
                reference_source = self._references[candidate.reference_index]
                alignment = WaveformAlignment.refine(target, source.sample_rate, reference_source, candidate)
                if alignment is None:
                    continue
                # 継続位置と検索結果が同じ対応へ収束した場合は、FIR で吸収できるずれの範囲で重複を除く
                ## 同じ対応は1つの候補として推定し、異なる対応だけを別候補として記録する
                if any(
                    reference_index == candidate.reference_index
                    and abs(checked.start_seconds - alignment.start_seconds) * source.sample_rate <= self.filter_taps
                    and abs(checked.rate_ratio - alignment.rate_ratio) * len(target) <= self.filter_taps
                    for reference_index, checked in checked_alignments
                ):
                    continue
                checked_alignments.append((candidate.reference_index, alignment))
                reason = 'no_consistent_reduction'
                left_context = self.filter_taps - 1 - self.filter_taps // 2
                reference = WaveformAlignment.sample(
                    reference_source,
                    alignment.start_seconds - left_context / source.sample_rate * alignment.rate_ratio,
                    len(target) + self.filter_taps - 1,
                    source.sample_rate,
                    alignment.rate_ratio,
                )
                candidate_estimate = ReferenceFilter.estimate(target, reference, source.sample_rate, self.filter_taps)
                if candidate_estimate is None:
                    continue
                # 同じフィルタ長で未使用区間を比較し、共通部分しか区別できない版は候補として残す
                if estimate is not None and abs(candidate_estimate.improvement - estimate.improvement) <= 0.002:
                    if candidate_estimate.improvement > estimate.improvement and chosen is not None:
                        previous_candidate, previous_alignment = chosen
                        alternatives.append(
                            ReferenceMatch(
                                str(self._references[previous_candidate.reference_index].path),
                                previous_alignment.start_seconds,
                                previous_alignment.rate_ratio,
                            )
                        )
                    else:
                        alternatives.append(
                            ReferenceMatch(
                                str(reference_source.path),
                                alignment.start_seconds,
                                alignment.rate_ratio,
                            )
                        )
                if estimate is None or candidate_estimate.improvement > estimate.improvement:
                    if estimate is not None and candidate_estimate.improvement - estimate.improvement > 0.002:
                        alternatives.clear()
                    estimate = candidate_estimate
                    chosen = (candidate, alignment)
        if estimate is not None and chosen is not None:
            candidate, alignment = chosen
            region = Region(
                start,
                stop,
                'applied',
                'validated_reference',
                reference=str(self._references[candidate.reference_index].path),
                reference_start_seconds=alignment.start_seconds,
                rate_ratio=alignment.rate_ratio,
                alternatives=tuple(dict.fromkeys(alternatives)),
                estimated_reference_energy_ratio=estimate.energy_ratio,
                applied_ranges=tuple((start + first, start + last) for first, last in estimate.applied_ranges),
            )
        else:
            region = Region(start, stop, 'skipped', reason)
        return estimate, region

    def _process(
        self, source: AudioSource, sink: Callable[[Audio], None], progress: Callable[[int, int], None] | None
    ) -> CancellationResult:
        """
        5秒窓を2.5秒ずつ進め、減算した区間を順に出力する。

        Args:
            source (AudioSource): 開いている入力音声
            sink (Callable[[Audio], None]): 順番に確定した出力区間を受け取る関数
            progress (Callable[[int, int], None] | None): 進捗を受け取る任意のコールバック

        Returns:
            CancellationResult: 全入力の処理結果
        """

        if self._is_closed is True:
            raise ValueError('Canceller is closed.')
        started_at = time.perf_counter()
        if self._index is None and len(self._references) > 0:
            self._index = ReferenceIndex(self._references)
        window_length = round(source.sample_rate * 5)
        hop_length = round(source.sample_rate * 2.5)
        short_length = round(source.sample_rate * 3)
        correction = np.zeros((window_length, source.channels), dtype=np.float32)
        weights = np.zeros(window_length, dtype=np.float32)
        regions: list[Region] = []
        input_peak = 0.0
        output_peak = 0.0
        input_energy = 0.0
        removed_energy = 0.0
        start = 0
        # 直近で減算を適用した参照の時間対応
        ## BGM は数秒で止まったり戻ったりしないので、同じ参照が続いている間は検索や検証に失敗した窓もこの対応から減算する
        track: Region | None = None
        track_start = 0
        track_misses = 0
        # この窓数だけ続けて減算できなければ、曲が止まったか切り替わったとみなして追跡を終える
        maximum_track_misses = 4
        while start < source.frames:
            stop = min(source.frames, start + window_length)
            target = source.read(start, stop)
            estimate, region = self._match_window(source, start, target, track)
            prediction = estimate.audio if estimate is not None else None
            window_regions = [region]
            matched_samples = (
                sum(last - first for first, last in estimate.applied_ranges) if estimate is not None else 0
            )
            # 追跡中の参照と同じ曲・同じ時間の進み方で一致した窓は、この窓自身の位置合わせを使って連続区間として扱う
            ## 窓単独の判定では発話が強い瞬間に減算が途切れるため、区間の採用判定を緩めた推定でやり直す
            ## 別の位置にも一致した場合は、未使用区間での改善量を比べて参照の切り替えを判断する
            is_on_track = False
            if (
                track is not None
                and track.reference is not None
                and track.reference_start_seconds is not None
                and region.status == 'applied'
                and region.reference == track.reference
                and region.reference_start_seconds is not None
            ):
                expected_start = track.reference_start_seconds + (start - track_start) / source.sample_rate * (
                    track.rate_ratio if track.rate_ratio is not None else 1.0
                )
                is_on_track = abs(region.reference_start_seconds - expected_start) <= 0.01
            continuations: list[tuple[str, float, float]] = []
            if is_on_track and matched_samples < len(target):
                assert region.reference is not None and region.reference_start_seconds is not None
                continuations.append((region.reference, region.reference_start_seconds, region.rate_ratio or 1.0))
            elif (
                track is not None
                and track.reference is not None
                and track.reference_start_seconds is not None
                and is_on_track is False
                and track_misses < maximum_track_misses
            ):
                # 追跡中の参照が続いている前提で、直近の対応から進めた位置を使う
                ratio = track.rate_ratio if track.rate_ratio is not None else 1.0
                continuations.append(
                    (
                        track.reference,
                        track.reference_start_seconds + (start - track_start) / source.sample_rate * ratio,
                        ratio,
                    )
                )
            # 新しい対応の始まりでは次の窓も調べ、先の区間で確認できた位置から現在の参照位置を逆算する
            ## 冒頭の声が強い窓や繰り返しのある曲でも、直後に明瞭な対応があれば候補を比較できる
            ## 短い断片では偶然の相関を見分けにくいため、通常の短い検索と同じ3秒以上の対応を継続位置の根拠にする
            if is_on_track is False and start + hop_length + short_length <= source.frames and self._index is not None:
                next_start = start + hop_length
                next_target = source.read(next_start, min(source.frames, next_start + window_length))
                _, next_region = self._match_window(source, next_start, next_target, track)
                if (
                    next_region.status == 'applied'
                    and next_region.reference is not None
                    and next_region.reference_start_seconds is not None
                ):
                    ratio = next_region.rate_ratio or 1.0
                    expected_start = next_region.reference_start_seconds - hop_length / source.sample_rate * ratio
                    # 同じ対応を二度推定しないよう、前の窓から得た継続候補と重複する場合はまとめる
                    if all(
                        reference_path != next_region.reference
                        or abs(continuation_start - expected_start) > self.filter_taps / source.sample_rate
                        or abs(continuation_ratio - ratio) * len(target) > self.filter_taps
                        for reference_path, continuation_start, continuation_ratio in continuations
                    ):
                        continuations.append((next_region.reference, expected_start, ratio))
            window_estimates = [(estimate, region)] if estimate is not None else []
            for reference_path, continuation_start, ratio in continuations:
                reference_source = next(item for item in self._references if str(item.path) == reference_path)
                left_context = self.filter_taps - 1 - self.filter_taps // 2
                reference = WaveformAlignment.sample(
                    reference_source,
                    continuation_start - left_context / source.sample_rate * ratio,
                    len(target) + self.filter_taps - 1,
                    source.sample_rate,
                    ratio,
                )
                continued = ReferenceFilter.estimate(
                    target, reference, source.sample_rate, self.filter_taps, continuous=True
                )
                # 前後の場面が同じ窓に入る場合に備え、検証済みの継続候補も区間ごとの比較へ残す
                if continued is not None:
                    continued_region = Region(
                        start,
                        stop,
                        'applied',
                        'track_continuity',
                        reference_path,
                        continuation_start,
                        ratio,
                        estimated_reference_energy_ratio=continued.energy_ratio,
                        applied_ranges=tuple((start + first, start + last) for first, last in continued.applied_ranges),
                    )
                    window_estimates.append((continued, continued_region))
                # 繰り返しのある曲では別の位置も窓全体に一致するため、継続位置との比較には減算の改善量を使う
                ## 編集点や曲の切り替えでは、新しく検索した対応の方が減算に有効ならそちらを残す
                if continued is not None and (
                    is_on_track or estimate is None or continued.improvement >= estimate.improvement
                ):
                    estimate = continued
                    prediction = continued.audio
                    matched_samples = sum(last - first for first, last in continued.applied_ranges)
                    region = Region(
                        start,
                        stop,
                        'applied',
                        'validated_reference' if is_on_track else 'track_continuity',
                        reference_path,
                        continuation_start,
                        ratio,
                        alternatives=region.alternatives if is_on_track else (),
                        estimated_reference_energy_ratio=continued.energy_ratio,
                        applied_ranges=tuple((start + first, start + last) for first, last in continued.applied_ranges),
                    )
                    window_regions = [region]
            # 異なる参照位置が有効な窓では、場面の前後を短い区間ごとに選び分ける
            ## 同じ対応の再推定だけなら、連続した参照として選んだ波形をそのまま使う
            if len(window_estimates) > 1 and any(
                item.reference != window_estimates[0][1].reference
                or (
                    item.reference_start_seconds is not None
                    and window_estimates[0][1].reference_start_seconds is not None
                    and abs(item.reference_start_seconds - window_estimates[0][1].reference_start_seconds) > 0.01
                )
                for _, item in window_estimates[1:]
            ):
                prediction, selected_ranges = ReferenceFilter.select_segments(
                    target, [item for item, _ in window_estimates], source.sample_rate, self.filter_taps
                )
                window_regions = [
                    replace(item, applied_ranges=tuple((start + first, start + last) for first, last in ranges))
                    for (_, item), ranges in zip(window_estimates, selected_ranges)
                    if len(ranges) > 0
                ]
                # クロスフェードで重なる範囲は1回だけ数え、短い窓での追加検索へ引き継ぐ
                support = np.zeros(len(target), dtype=np.bool_)
                for ranges in selected_ranges:
                    for first, last in ranges:
                        support[first:last] = True
                matched_samples = int(np.count_nonzero(support))
            # 5秒全体で一致しない部分があるときは、窓内の3秒区間を重ねて曲の切り替わりを再確認する
            ## 継続位置も含む候補を、それぞれの短い区間の波形で確認する
            if matched_samples < len(target) * 0.9 and self._index is not None and len(target) > short_length:
                short_prediction = np.zeros_like(target)
                short_weights = np.zeros(len(target), dtype=np.float32)
                short_regions: list[Region] = []
                overlap = short_length * 2 - len(target)
                for position in (0, len(target) - short_length):
                    short_estimate, short_region = self._match_window(
                        source, start + position, target[position : position + short_length], track
                    )
                    short_regions.append(short_region)
                    if short_estimate is None:
                        continue
                    # 対応区間の終端では平均の分母も滑らかに減らし、もう一方の減算量が急に変わるのを防ぐ
                    short_weight = ReferenceFilter.envelope(
                        short_length, source.sample_rate, short_estimate.applied_ranges
                    )
                    # 短い再検索の重なりでも残留を比べ、よく一致する側の減算量を保つ
                    short_weight *= ReferenceFilter.overlap_weights(
                        target[position : position + short_length], short_estimate.audio, source.sample_rate
                    )
                    fade = np.sin(np.linspace(0, np.pi / 2, overlap, dtype=np.float32)) ** 2
                    if position == 0:
                        short_weight[-overlap:] *= fade[::-1]
                    else:
                        short_weight[:overlap] *= fade
                    short_prediction[position : position + short_length] += short_estimate.audio * short_weight[:, None]
                    short_weights[position : position + short_length] += short_weight
                short_matched = short_weights > 0
                # 一致しない側の窓を重みに含めず、独立に確認できた参照の減算量を保つ
                if np.count_nonzero(short_matched) > matched_samples:
                    prediction = np.divide(
                        short_prediction,
                        np.maximum(short_weights[:, None], np.float32(1e-12)),
                        dtype=np.float32,
                    )
                    edges = np.diff(np.pad(short_matched.astype(np.int8), (1, 1)))
                    ranges = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
                    prediction *= ReferenceFilter.envelope(len(target), source.sample_rate, ranges)[:, None]
                    window_regions = short_regions
            # 短い区間だけで対応が見つかった場合も、最後に確認できた位置から次の窓を探す
            applied_regions = [item for item in window_regions if item.status == 'applied']
            if len(applied_regions) > 0:
                track = max(
                    applied_regions,
                    key=lambda item: (
                        max((last for _, last in item.applied_ranges), default=item.stop_sample),
                        item.start_sample,
                    ),
                )
                track_start = track.start_sample
                track_misses = 0
            elif track is not None:
                track_misses += 1
                if track_misses >= maximum_track_misses:
                    track = None
            regions.extend(window_regions)

            # 一致を確認した範囲だけを平均の分母へ含め、隣の見送り窓が重なっても減算量を保つ
            weight = np.sin(np.pi * (np.arange(len(target)) + 0.5) / window_length).astype(np.float32) ** 2
            is_last = stop == source.frames
            if start == 0:
                weight[:hop_length] = 1
            if is_last:
                # 直前窓の重みが減る分だけを補い、端数のある最終窓でも重みの合計を連続に保つ
                weight = np.maximum(weight, 1 - weights[: len(target)])
            if prediction is not None:
                # 参照位置の選択と検証を済ませてから、音色と短い音量変化へ減算成分を合わせる
                ## 自由度の高い補正を候補比較から分け、未使用区間で確かめた対応だけを利用する
                prediction = ReferenceFilter.refine(target, prediction, source.sample_rate)
                # 補正後の予測に減算成分がある範囲を求め、予測が0へ切り替わる箇所もフェードする
                ## 波形と平均の重みを同じ範囲で滑らかに戻し、隣の有効な予測へ減算を引き継ぐ
                edges = np.diff(np.pad(np.any(prediction != 0, axis=1).astype(np.int8), (1, 1)))
                prediction_ranges = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
                envelope = ReferenceFilter.envelope(len(target), source.sample_rate, prediction_ranges)
                prediction *= envelope[:, None]
                weight *= envelope
                # 有効な窓がここで終わる場合も、短いフェードで入力へ滑らかに戻す
                ## 両隣にも対応がある場合は、窓の端の重みが小さいため減算量をほぼ保てる
                fade_length = min(round(source.sample_rate * 0.01), len(target) // 2)
                if fade_length > 0:
                    fade = np.linspace(0, 1, fade_length, dtype=np.float32)
                    if start > 0:
                        prediction[:fade_length] *= fade[:, None]
                    if stop < source.frames:
                        prediction[-fade_length:] *= fade[::-1, None]
                # 同じ時刻の予測を比べ、残留が小さい窓を重くして減算量を平均する
                ## 倍率を掛けるのはここで出力する範囲だけとし、後半は対応範囲の重みで次の窓へ引き継ぐ
                ## 最終窓の補完にも対応範囲の重みを使うことで、予測の終端で隣の減算量へ滑らかに接続する
                emit_length = len(target) if is_last else hop_length
                previous_prediction = np.divide(
                    correction[:emit_length],
                    np.maximum(weights[:emit_length, None], np.float32(1e-12)),
                    dtype=np.float32,
                )
                previous_factors = ReferenceFilter.overlap_weights(
                    target[:emit_length], previous_prediction, source.sample_rate
                )
                correction[:emit_length] *= previous_factors[:, None]
                weights[:emit_length] *= previous_factors
                weight[:emit_length] *= ReferenceFilter.overlap_weights(target, prediction, source.sample_rate)[
                    :emit_length
                ]
                weights[: len(target)] += weight
                correction[: len(target)] += prediction * weight[:, None]
            emit_length = len(target) if is_last else hop_length
            removed = np.divide(
                correction[:emit_length],
                np.maximum(weights[:emit_length, None], np.float32(1e-12)),
                dtype=np.float32,
            )
            output = target[:emit_length] - removed
            sink(output)
            input_peak = max(input_peak, float(np.max(np.abs(target[:emit_length]))))
            output_peak = max(output_peak, float(np.max(np.abs(output))))
            input_energy += float(np.sum(target[:emit_length].astype(np.float64) ** 2))
            removed_energy += float(np.sum(removed.astype(np.float64) ** 2))
            start += emit_length
            if progress is not None:
                progress(start, source.frames)
            if is_last:
                break
            # 次の入力窓と重なる後半だけを保持する
            correction[:-hop_length] = correction[hop_length:]
            correction[-hop_length:] = 0
            weights[:-hop_length] = weights[hop_length:]
            weights[-hop_length:] = 0
        return CancellationResult(
            source.sample_rate,
            source.frames,
            source.channels,
            input_peak,
            output_peak,
            removed_energy / input_energy if input_energy > 0 else None,
            time.perf_counter() - started_at,
            regions,
            filter_taps=self.filter_taps,
        )


def cancel(
    audio: Audio, sample_rate: int, references: Sequence[str | Path] = (), *, filter_taps: int = 64
) -> CancellationResult:
    """
    NumPy 波形を1回だけ処理し、参照ファイルを閉じて結果を返す。

    Args:
        audio (Audio): float32 の入力波形
        sample_rate (int): 入力のサンプルレート
        references (Sequence[str | Path]): 参照ファイルの一覧
        filter_taps (int): 参照の対応を検証する FIR の長さ

    Returns:
        CancellationResult: 出力波形と処理情報
    """

    with Canceller(references, filter_taps=filter_taps) as canceller:
        return canceller.cancel(audio, sample_rate)


def cancel_file(
    input_path: str | Path,
    output_path: str | Path,
    references: Sequence[str | Path] = (),
    *,
    overwrite: bool = False,
    filter_taps: int = 64,
) -> CancellationResult:
    """
    音声ファイルを1回だけ処理し、float32 WAV と処理情報を返す。

    Args:
        input_path (str | Path): 処理対象の音声
        output_path (str | Path): 出力 WAV の保存先
        references (Sequence[str | Path]): 参照ファイルの一覧
        overwrite (bool): 既存の出力ファイルを置き換えるか
        filter_taps (int): 参照の対応を検証する FIR の長さ

    Returns:
        CancellationResult: 保存先と処理情報
    """

    with Canceller(references, filter_taps=filter_taps) as canceller:
        return canceller.cancel_file(input_path, output_path, overwrite=overwrite)

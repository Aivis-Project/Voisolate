"""参照検索から減算までをまとめ、波形と処理区間を返す公開 API。"""

import errno
import os
import shutil
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any, Literal, Self

import numpy as np
import soundfile as sf

from voisolate.audio import Audio, AudioSource
from voisolate.filtering import ReferenceEstimate, ReferenceFilter
from voisolate.matching import Alignment, ReferenceCandidate, ReferenceIndex, WaveformAlignment


ALGORITHM_REVISION = '2026-09-14.2'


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
        参照音声を開き、短い減算フィルタの長さを設定する。

        フィルタの推定には、参照チャンネル数とタップ数の積を一辺とする正方行列を使います。
        長いフィルタではメモリ使用量が二乗で増え、処理時間も長くなるため、通常は既定値を使います。

        Args:
            references (Sequence[str | Path]): 検索対象の参照ファイル (空なら入力をそのまま返す)
            filter_taps (int): 参照チャンネルごとの FIR 長 (既定は64タップ)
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

    def _match_window(self, source: AudioSource, start: int, target: Audio) -> tuple[ReferenceEstimate | None, Region]:
        """
        1つの入力窓から参照を探し、未使用区間で確認した減算量を返す。

        Args:
            source (AudioSource): 入力音声 (帯域特徴の区間読み出しに使う)
            start (int): 入力窓の先頭サンプル
            target (Audio): この窓の元波形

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
            for candidate in candidates:
                reference_source = self._references[candidate.reference_index]
                alignment = WaveformAlignment.refine(target, source.sample_rate, reference_source, candidate)
                if alignment is None:
                    continue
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
            estimate, region = self._match_window(source, start, target)
            prediction = estimate.audio if estimate is not None else None
            window_regions = [region]
            matched_samples = (
                sum(last - first for first, last in estimate.applied_ranges) if estimate is not None else 0
            )
            # 追跡中の参照と同じ曲・同じ時間の進み方で一致した窓は、この窓自身の位置合わせを使って連続区間として扱う
            ## 窓単独の判定では発話が強い瞬間に減算が途切れるため、区間の採用判定を緩めた推定でやり直す
            ## 追跡中の参照と別の曲に一致した窓は、そこから新しい追跡を始める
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
            continuation: tuple[str, float, float] | None = None
            if is_on_track and matched_samples < len(target):
                assert region.reference is not None and region.reference_start_seconds is not None
                continuation = (region.reference, region.reference_start_seconds, region.rate_ratio or 1.0)
            elif (
                track is not None
                and track.reference is not None
                and track.reference_start_seconds is not None
                and is_on_track is False
                and (region.status == 'skipped' or matched_samples < len(target) * 0.9)
                and track_misses < maximum_track_misses
            ):
                # 追跡中の参照が続いている前提で、直近の対応から進めた位置を使う
                ratio = track.rate_ratio if track.rate_ratio is not None else 1.0
                continuation = (
                    track.reference,
                    track.reference_start_seconds + (start - track_start) / source.sample_rate * ratio,
                    ratio,
                )
            if continuation is not None:
                reference_path, continuation_start, ratio = continuation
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
                if continued is not None:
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
            # 追跡の更新: 減算できた窓はその対応を次の窓の予測に使い、できなかった窓は失敗回数を数える
            if region.status == 'applied':
                track = region
                track_start = start
                track_misses = 0
            elif track is not None:
                track_misses += 1
                if track_misses >= maximum_track_misses:
                    track = None
            # 5秒全体で一致しない部分があるときは、窓内の3秒区間を重ねて曲の切り替わりを再確認する
            ## 隣接窓の参照を流用せず、それぞれの短い区間から独立に位置を求める
            short_length = round(source.sample_rate * 3)
            if matched_samples < len(target) * 0.9 and self._index is not None and len(target) > short_length:
                short_prediction = np.zeros_like(target)
                short_weights = np.zeros(len(target), dtype=np.float32)
                short_regions: list[Region] = []
                overlap = short_length * 2 - len(target)
                for position in (0, len(target) - short_length):
                    short_estimate, short_region = self._match_window(
                        source, start + position, target[position : position + short_length]
                    )
                    short_regions.append(short_region)
                    if short_estimate is None:
                        continue
                    # 対応区間の終端では平均の分母も滑らかに減らし、もう一方の減算量が急に変わるのを防ぐ
                    short_weight = ReferenceFilter.envelope(
                        short_length, source.sample_rate, short_estimate.applied_ranges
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
                    prediction = short_prediction / np.maximum(short_weights[:, None], np.float32(1e-12))
                    edges = np.diff(np.pad(short_matched.astype(np.int8), (1, 1)))
                    ranges = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
                    prediction *= ReferenceFilter.envelope(len(target), source.sample_rate, ranges)[:, None]
                    window_regions = short_regions
            regions.extend(window_regions)

            # 対応する窓の重みで減算量を平均し、見送り窓の寄与は元音声のまま保つ
            weight = np.sin(np.pi * (np.arange(len(target)) + 0.5) / window_length).astype(np.float32) ** 2
            is_last = stop == source.frames
            if start == 0:
                weight[:hop_length] = 1
            if is_last:
                # 直前窓の重みが減る分だけを補い、端数のある最終窓でも重みの合計を連続に保つ
                weight = np.maximum(weight, 1 - weights[: len(target)])
            weights[: len(target)] += weight
            if prediction is not None:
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
        filter_taps (int): 減算フィルタの長さ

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
        filter_taps (int): 減算フィルタの長さ

    Returns:
        CancellationResult: 保存先と処理情報
    """

    with Canceller(references, filter_taps=filter_taps) as canceller:
        return canceller.cancel_file(input_path, output_path, overwrite=overwrite)

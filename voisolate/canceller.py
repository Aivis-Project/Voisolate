"""参照検索から減算までをまとめ、波形と処理区間を返す公開 API。"""

import os
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import CancelledError, Future, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import TracebackType
from typing import Any, Literal, Self

import numpy as np
import soundfile as sf
from threadpoolctl import threadpool_limits

from voisolate.audio import Audio, AudioOutput, AudioSource, ReferenceTracks
from voisolate.filtering import ReferenceFilter
from voisolate.matching import ReferenceIndex
from voisolate.mixing import ReferenceMixing
from voisolate.progress import DetailedProgressCallback, ProgressUpdate, report_progress
from voisolate.timeline import MatchedScene, TimelineAlignment


ALGORITHM_REVISION = '2026-09-15.17'


def _estimate_window(
    target: Audio,
    aligned: Audio,
    separate: list[Audio] | None,
    sample_rate: int,
    is_aggressive: bool,
    filter_taps: int,
    band_workers: int,
    cancel_event: Event | None = None,
) -> Audio:
    """
    読み出し済みの1窓から減算成分を推定し、ファイルハンドルを持たない並列処理単位にする。

    Args:
        target (Audio): 入力窓の波形
        aligned (Audio): 入力へ整列した参照波形
        separate (list[Audio] | None): 参照位置ごとに分けた波形 (単一位置なら省略)
        sample_rate (int): 全波形に共通するサンプルレート
        is_aggressive (bool): 残す声への影響を許容し、参照成分の除去を優先するか
        filter_taps (int): 複数位置の配合率を求める区間長の基準サンプル数
        band_workers (int): 同時に推定する周波数成分の上限
        cancel_event (Event | None): 割り込み後の処理を推定段階の間で停止する通知

    Returns:
        Audio: 入力窓から減算する参照成分
    """

    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError
    # チャンネル数が異なる参照は、全チャンネルを使って音色と音量を一緒に推定する
    ## 通常モードでは音色を短いインパルス応答へ絞り、独立した主声への追従を抑える
    ## 強力モードでは同じチャンネル数の単一参照も帯域ごとに推定する
    if aligned.shape[1] != target.shape[1] or is_aggressive is True:
        prediction = ReferenceMixing.fit(
            target,
            [aligned],
            sample_rate,
            is_aggressive=is_aggressive,
            _max_workers=band_workers,
        )
    else:
        prediction = ReferenceFilter.refine(target, aligned, sample_rate)
    if cancel_event is not None and cancel_event.is_set():
        raise CancelledError
    # 同じシーンでも位置の切り替えと同時混在があるため、両方の推定を局所的に配合する
    ## 対応を確認した位置は主声の大きさにかかわらず保持し、参照ごとの寄与を推定する
    if separate is not None:
        multiple = ReferenceMixing.fit(
            target,
            separate,
            sample_rate,
            is_aggressive=is_aggressive,
            _max_workers=band_workers,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise CancelledError
        prediction = ReferenceMixing.blend(target, prediction, multiple, sample_rate, filter_taps)
    return prediction


@dataclass(frozen=True, slots=True)
class ReferenceMatch:
    """
    同じ区間の候補として残す、参照ファイルごとの時間対応。
    """

    reference: str | tuple[str, ...]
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
    reference: str | tuple[str, ...] | None = None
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
    filter_taps: int = 64
    audio: Audio | None = None
    output_path: Path | None = None
    is_aggressive: bool = False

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
            'filter_taps': self.filter_taps,
            'is_aggressive': self.is_aggressive,
            'output_path': str(self.output_path) if self.output_path is not None else None,
            'regions': [asdict(region) for region in self.regions],
        }


class Canceller:
    """
    同じ参照の検索用特徴を再利用し、複数の入力から対応する成分を減算する。
    """

    def __init__(
        self,
        references: Sequence[str | Path | ReferenceTracks] = (),
        *,
        filter_taps: int = 64,
        is_aggressive: bool = False,
        on_progress_detail: DetailedProgressCallback | None = None,
    ) -> None:
        """
        参照音声を開き、参照位置の配合を推定する区間長の基準を設定する。

        複数の参照位置を併用するときは、`filter_taps` の4倍か0.5秒分のサンプル数の大きい方を1区間として配合率を求めます。
        音色補正の長さはサンプルレートに応じて内部で決まります。通常は既定値を使います。

        Args:
            references (Sequence[str | Path | ReferenceTracks]): 検索対象の参照ファイル (空なら入力をそのまま返す)
            filter_taps (int): 参照位置の配合を推定する区間長の基準サンプル数 (既定は64)
            is_aggressive (bool): 残す声への影響を許容し、参照成分の除去を優先するか
            on_progress_detail (DetailedProgressCallback | None): 参照準備から減算までの実処理数を受け取る通知先
        """

        if filter_taps < 1 or filter_taps > 4096:
            raise ValueError('filter_taps must be between 1 and 4096.')
        # 参照ファイルと一時デコードをまとめて閉じ、開きかけの失敗でも回収する
        self._stack = ExitStack()
        self._on_progress_detail = on_progress_detail
        try:
            self._references: list[AudioSource] = []
            for index, path in enumerate(references):
                report_progress(
                    on_progress_detail,
                    ProgressUpdate('references', index, len(references), 'references', 'Open references'),
                )
                self._references.append(
                    self._stack.enter_context(
                        AudioSource(
                            path,
                            on_decode=lambda completed: report_progress(
                                on_progress_detail,
                                ProgressUpdate(
                                    'references',
                                    completed,
                                    unit='microseconds',
                                    step='Decode reference',
                                ),
                            ),
                        )
                    )
                )
            report_progress(
                on_progress_detail,
                ProgressUpdate(
                    'references', len(references), len(references), 'references', 'Open references', status='completed'
                ),
            )
        except BaseException:
            self._stack.close()
            raise
        # 他の操作へ1コア分を残し、Python の処理が多い候補検証は少数のスレッドで進める
        ## 候補検証は多並列で待ち合わせが増えやすいため、4並列を上限とする
        self._cpu_workers = max(1, (os.process_cpu_count() or 1) - 1)
        self._search_executor = ThreadPoolExecutor(max_workers=min(4, self._cpu_workers))
        # 検索用特徴は初回の処理で作り、同じインスタンスからの次の入力へ再利用する
        self._index: ReferenceIndex | None = None
        # 参照の前後余白と、複数位置の配合を推定する最小区間の基準を保持する
        self.filter_taps = filter_taps
        # _process() で使う推定方法と、処理結果に記録する動作モードを保持する
        self.is_aggressive = is_aggressive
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

        # 読み出し中のワーカーを先に終了し、一時デコードは全読み出しの後に回収する
        self._search_executor.shutdown(wait=True, cancel_futures=True)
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
        protected_paths = [input_path, *(path for reference in self._references for path in reference.paths)]
        if output_path in protected_paths or (
            output_path.exists() and any(path.exists() and output_path.samefile(path) for path in protected_paths)
        ):
            raise ValueError('Output must differ from the input and reference files.')
        if output_path.suffix.lower() != '.wav':
            raise ValueError('Output must use the .wav extension for float32 WAV audio.')
        if output_path.exists() and overwrite is False:
            raise FileExistsError(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        # 完成した出力だけを保存先へ反映し、処理途中で失敗した場合は元のファイルを保つ
        with (
            AudioSource(
                input_path,
                on_decode=lambda completed: report_progress(
                    self._on_progress_detail,
                    ProgressUpdate(
                        'subtract',
                        completed,
                        unit='microseconds',
                        step='Decode input',
                        detail=input_path.name,
                    ),
                ),
            ) as source,
            TemporaryDirectory(prefix='.voisolate-', dir=output_path.parent) as temporary,
        ):
            report_progress(
                self._on_progress_detail,
                ProgressUpdate(
                    'decode',
                    detail=f'{source.sample_rate:,} Hz · {source.channels} channels · {source.frames / source.sample_rate:.2f}s',
                    status='completed',
                ),
            )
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
            AudioOutput.publish(temporary_path, output_path, overwrite=overwrite)
        result.output_path = output_path
        return result

    def _process(
        self, source: AudioSource, sink: Callable[[Audio], None], progress: Callable[[int, int], None] | None
    ) -> CancellationResult:
        """
        入力全体の時間対応を先に確定し、各シーンの参照成分を連続して減算する。

        Args:
            source (AudioSource): 開いている入力音声
            sink (Callable[[Audio], None]): 順番に確定した出力区間を受け取る関数
            progress (Callable[[int, int], None] | None): 全処理の進捗を受け取る任意のコールバック

        Returns:
            CancellationResult: 全入力の処理結果
        """

        if self._is_closed is True:
            raise ValueError('Canceller is closed.')
        cancel_event = Event()
        started_at = time.perf_counter()
        # 複数トラックをまとめた参照は全ファイル名を記録し、単一ファイルの表現は維持する
        reference_names: list[str | tuple[str, ...]] = [
            str(reference.paths[0]) if len(reference.paths) == 1 else tuple(str(path) for path in reference.paths)
            for reference in self._references
        ]
        if self._index is None and len(self._references) > 0:
            try:
                self._index = ReferenceIndex(
                    self._references,
                    executor=self._search_executor,
                    on_progress_detail=self._on_progress_detail,
                    cancel_event=cancel_event,
                )
            except BaseException:
                cancel_event.set()
                raise
        elif self._index is not None:
            report_progress(
                self._on_progress_detail,
                ProgressUpdate(
                    'references',
                    len(self._references),
                    len(self._references),
                    'references',
                    detail='Reusing prepared references',
                    status='completed',
                ),
            )

        def search_progress(fraction: float) -> None:
            """
            参照位置の検索を全処理の最初の25%へ割り当てる。

            Args:
                fraction (float): 参照位置の検索で処理済みの割合
            """

            if progress is not None:
                progress(round(source.frames * fraction / 4), source.frames)

        def alignment_progress(fraction: float) -> None:
            """
            シーンの範囲と時刻調整の確定を、検索に続く進捗として返す。

            Args:
                fraction (float): シーンの整列で処理済みの割合
            """

            if progress is not None:
                progress(round(source.frames * (0.25 + fraction / 4)), source.frames)

        # 減算を試してから次の参照を探す順序を避け、入力全体の位置関係を先に確定する
        scenes: list[MatchedScene] = []
        if self._index is not None:
            try:
                anchors = TimelineAlignment.collect(
                    source,
                    self._references,
                    self._index,
                    search_progress,
                    executor=self._search_executor,
                    on_progress_detail=self._on_progress_detail,
                    cancel_event=cancel_event,
                )
            except BaseException:
                cancel_event.set()
                raise
            # 長い波形の比較は独立した30秒区間へ分かれるため、利用可能なコアへ配る
            with ThreadPoolExecutor(max_workers=self._cpu_workers) as executor:
                try:
                    scenes = TimelineAlignment.locate(
                        source,
                        self._references,
                        anchors,
                        alignment_progress,
                        executor=executor,
                        on_progress_detail=self._on_progress_detail,
                        cancel_event=cancel_event,
                    )
                except BaseException:
                    cancel_event.set()
                    raise
        regions: list[Region] = []
        input_peak = 0.0
        output_peak = 0.0
        input_energy = 0.0
        removed_energy = 0.0
        emitted = 0

        def emit(original: Audio, removed: Audio | None = None) -> None:
            """
            確定した区間を出力し、波形の統計と進捗を更新する。

            Args:
                original (Audio): 次に出力する入力区間
                removed (Audio | None): 同じ区間から減算する参照成分 (省略時は入力を保持)
            """

            nonlocal input_peak, output_peak, input_energy, removed_energy, emitted
            output = original if removed is None else original - removed
            sink(output)
            input_peak = max(input_peak, float(np.max(np.abs(original))))
            output_peak = max(output_peak, float(np.max(np.abs(output))))
            input_energy += float(np.sum(original.astype(np.float64) ** 2))
            if removed is not None:
                removed_energy += float(np.sum(removed.astype(np.float64) ** 2))
            emitted += len(output)
            report_progress(
                self._on_progress_detail,
                ProgressUpdate(
                    'subtract',
                    emitted,
                    source.frames,
                    'samples',
                    'Write processed audio',
                    detail=f'Audio: {emitted / source.sample_rate:.2f}/{source.frames / source.sample_rate:.2f}s',
                    status='completed' if emitted == source.frames else 'running',
                ),
            )
            if progress is not None:
                # 参照なしでは読み出しと出力だけなので、出力したサンプル数を全処理の進捗にする
                completed = emitted if self._index is None else round(source.frames / 2 + emitted / 2)
                progress(completed, source.frames)

        window_length = source.sample_rate * 5
        hop_length = max(1, round(source.sample_rate * 2.5))
        left_context = self.filter_taps - 1 - self.filter_taps // 2
        window_count = sum(
            1
            + max(
                0,
                (scene.stop_sample - scene.start_sample - window_length + hop_length - 1) // hop_length,
            )
            for scene in scenes
        )
        window_workers = min(max(1, window_count), self._cpu_workers)
        band_workers = min(8, max(1, self._cpu_workers // window_workers))
        completed_windows = 0
        report_progress(self._on_progress_detail, ProgressUpdate('subtract', total=window_count, unit='windows'))
        # 数値計算が GIL を解放するため、窓をスレッドへ配り、計算ライブラリの常駐領域を共有する
        executor = ThreadPoolExecutor(max_workers=window_workers) if window_workers > 1 else None
        # 行列演算の内部並列を1本へ絞り、窓と帯域へ割り当てた CPU 数に収める
        ## 呼び出し元も同じ数値計算ライブラリを使うため、処理の終了時に元の設定へ戻す
        native_limits = threadpool_limits(limits=1, user_api='blas')

        def prepare_windows() -> Iterator[tuple[int, int, Audio, Audio, list[Audio] | None]]:
            """
            シーンをまたいで窓を順番に読み、並列計算に渡す波形を作る。

            Yields:
                tuple[int, int, Audio, Audio, list[Audio] | None]: 開始・終了サンプル、入力、整列した参照、位置ごとの参照
            """

            for scene in scenes:
                positions = {(match.reference_index, match.offset_seconds, match.rate_ratio) for match in scene.matches}
                for first in range(scene.start_sample, scene.stop_sample, hop_length):
                    stop = min(scene.stop_sample, first + window_length)
                    target = source.read(first, stop)
                    aligned = TimelineAlignment.sample(
                        scene,
                        self._references,
                        first - left_context,
                        stop + self.filter_taps // 2,
                        source.sample_rate,
                    )
                    # 精密に整列した参照はそのまま使い、音量が変わる前提で音色と音量を一緒に推定する
                    ## 先に音量一定の FIR を挟むと、フェードや時刻調整の誤差まで音色へ取り込んでしまう
                    aligned = aligned[left_context : left_context + len(target)]
                    separate: list[Audio] | None = None
                    if len(positions) > 1:
                        separated = TimelineAlignment.sample(
                            scene,
                            self._references,
                            first - left_context,
                            stop + self.filter_taps // 2,
                            source.sample_rate,
                            should_separate_positions=True,
                        )[left_context : left_context + len(target)]
                        channels = self._references[scene.matches[0].reference_index].channels
                        separate = [
                            separated[:, index : index + channels] for index in range(0, separated.shape[1], channels)
                        ]
                    yield first, stop, target, aligned, separate
                    # 末尾を含む窓より後ろは同じサンプルを再度処理するため、最初の末尾窓で止める
                    if stop == scene.stop_sample:
                        break

        windows = prepare_windows()
        pending: deque[tuple[int, int, Audio, Future[Audio]]] = deque()

        def wait_for_window(future: Future[Audio]) -> Audio:
            """
            先頭の窓を待つ間も完了数を通知し、合成は送信順で行う。

            Args:
                future (Future[Audio]): 次に合成する窓の推定処理

            Returns:
                Audio: その窓から減算する参照成分
            """

            if self._on_progress_detail is not None:
                while True:
                    # 完了した別の窓も数え、遅い先頭の窓を待つ間の進捗を表示する
                    finished = sum(item[3].done() and item[3].exception() is None for item in pending)
                    finished += int(future.done() and future.exception() is None)
                    report_progress(
                        self._on_progress_detail,
                        ProgressUpdate('subtract', completed_windows + finished, window_count, 'windows'),
                    )
                    if future.done():
                        break
                    wait((future,), timeout=0.1)
            return future.result()

        # シーンのない範囲も同じサンプル位置へ出力し、出力長と元波形のピークを保持する
        try:
            for scene_index, scene in enumerate(scenes):
                scene_windows = 1 + max(
                    0, (scene.stop_sample - scene.start_sample - window_length + hop_length - 1) // hop_length
                )
                if emitted < scene.start_sample:
                    regions.append(Region(emitted, scene.start_sample, 'skipped', 'no_reference_match'))
                    for first in range(emitted, scene.start_sample, window_length):
                        emit(source.read(first, min(scene.start_sample, first + window_length)))
                correction = np.zeros((window_length, source.channels), dtype=np.float32)
                weights = np.zeros(window_length, dtype=np.float32)
                match_input_energy = np.zeros(len(scene.matches), dtype=np.float64)
                match_removed_energy = np.zeros(len(scene.matches), dtype=np.float64)
                reference_positions = dict.fromkeys(
                    (match.reference_index, match.offset_seconds, match.rate_ratio) for match in scene.matches
                )

                def apply_window(first: int, stop: int, target: Audio, prediction: Audio) -> None:
                    """
                    推定済みの窓を元の順番で重ね、確定した前半を出力する。

                    Args:
                        first (int): 入力窓の開始サンプル
                        stop (int): 入力窓の終了サンプル
                        target (Audio): 入力窓の波形
                        prediction (Audio): 入力窓から減算する参照成分
                    """

                    nonlocal completed_windows
                    # 係数の推定範囲は重ねるが、減算の適用範囲はシーン全体で保つ
                    weight = np.sin(np.pi * (np.arange(len(target)) + 0.5) / window_length).astype(np.float32) ** 2
                    if first == scene.start_sample:
                        weight[:hop_length] = 1
                    is_last = stop == scene.stop_sample
                    if is_last is True:
                        weight[-hop_length:] = 1
                    # 同じ時刻の推定を残留量で重み付けし、よく一致した側の減算量を優先する
                    weight *= ReferenceFilter.overlap_weights(target, prediction, source.sample_rate)
                    weights[: len(target)] += weight
                    correction[: len(target)] += prediction * weight[:, None]
                    emit_length = len(target) if is_last is True else hop_length
                    removed = np.divide(
                        correction[:emit_length], np.maximum(weights[:emit_length, None], np.float32(1e-12))
                    )
                    # 参照の有無が変わる端だけを短く接続し、隣接するシーンの切り替えでは減算を続ける
                    positions = np.arange(first, first + emit_length)
                    fade_length = min(round(source.sample_rate * 0.01), (scene.stop_sample - scene.start_sample) // 2)
                    if fade_length > 0:
                        previous_stop = scenes[scene_index - 1].stop_sample if scene_index > 0 else 0
                        next_start = (
                            scenes[scene_index + 1].start_sample if scene_index + 1 < len(scenes) else source.frames
                        )
                        if scene.start_sample > previous_stop:
                            removed *= np.clip((positions - scene.start_sample) / fade_length, 0, 1)[:, None]
                        if scene.stop_sample < next_start:
                            removed *= np.clip((scene.stop_sample - 1 - positions) / fade_length, 0, 1)[:, None]
                    # 確定した減算波形を対応区間ごとに集計し、処理記録にも実際の減算量を残す
                    for match_index, match in enumerate(scene.matches):
                        start = max(first, match.start_sample) - first
                        last = min(first + emit_length, match.stop_sample) - first
                        if last > start:
                            match_input_energy[match_index] += np.sum(target[start:last].astype(np.float64) ** 2)
                            match_removed_energy[match_index] += np.sum(removed[start:last].astype(np.float64) ** 2)
                    emit(target[:emit_length], removed)
                    completed_windows += 1
                    if is_last is False:
                        # 重なる後半の推定だけを保持し、長いシーンでも作業波形の大きさを一定にする
                        correction[:-hop_length] = correction[hop_length:]
                        correction[-hop_length:] = 0
                        weights[:-hop_length] = weights[hop_length:]
                        weights[-hop_length:] = 0

                for _ in range(scene_windows):
                    if executor is None:
                        first, stop, target, aligned, separate = next(windows)
                        prediction = _estimate_window(
                            target,
                            aligned,
                            separate,
                            source.sample_rate,
                            self.is_aggressive,
                            self.filter_taps,
                            band_workers,
                            cancel_event,
                        )
                        apply_window(first, stop, target, prediction)
                        report_progress(
                            self._on_progress_detail,
                            ProgressUpdate('subtract', completed_windows, window_count, 'windows'),
                        )
                    else:
                        # 次のシーンも先読みし、短いシーンが続いても各コアへ独立した窓を配る
                        ## 送信待ちと完了待ちの配列を最大ワーカー数に抑え、長尺でも一定量だけ保持する
                        while len(pending) < window_workers:
                            prepared = next(windows, None)
                            if prepared is None:
                                break
                            first, stop, target, aligned, separate = prepared
                            pending.append(
                                (
                                    first,
                                    stop,
                                    target,
                                    executor.submit(
                                        _estimate_window,
                                        target,
                                        aligned,
                                        separate,
                                        source.sample_rate,
                                        self.is_aggressive,
                                        self.filter_taps,
                                        band_workers,
                                        cancel_event,
                                    ),
                                )
                            )
                        # 完了順にかかわらず送信順で回収し、浮動小数点の加算順と出力順を保つ
                        pending_first, pending_stop, pending_target, future = pending.popleft()
                        apply_window(pending_first, pending_stop, pending_target, wait_for_window(future))
                # 細かな時刻調整も実際の参照位置として記録し、適用範囲に途切れがないことを示す
                for match_index, match in enumerate(scene.matches):
                    regions.append(
                        Region(
                            match.start_sample,
                            match.stop_sample,
                            'applied',
                            'scene_correspondence',
                            reference=reference_names[match.reference_index],
                            reference_start_seconds=match.offset_seconds
                            + match.start_sample / source.sample_rate * match.rate_ratio,
                            rate_ratio=match.rate_ratio,
                            alternatives=tuple(
                                ReferenceMatch(
                                    reference_names[reference_index],
                                    offset + match.start_sample / source.sample_rate * ratio,
                                    ratio,
                                )
                                for reference_index, offset, ratio in reference_positions
                                if (reference_index, offset, ratio)
                                != (match.reference_index, match.offset_seconds, match.rate_ratio)
                            ),
                            estimated_reference_energy_ratio=(
                                float(match_removed_energy[match_index] / match_input_energy[match_index])
                                if match_input_energy[match_index] > 0
                                else 0.0
                            ),
                            applied_ranges=((match.start_sample, match.stop_sample),),
                        )
                    )
        except BaseException:
            cancel_event.set()
            raise
        finally:
            try:
                if executor is not None:
                    executor.shutdown(wait=True, cancel_futures=True)
            finally:
                native_limits.restore_original_limits()
        if emitted < source.frames:
            reason = 'no_references' if self._index is None else 'no_reference_match'
            regions.append(Region(emitted, source.frames, 'skipped', reason))
            for first in range(emitted, source.frames, window_length):
                emit(source.read(first, min(source.frames, first + window_length)))
        report_progress(
            self._on_progress_detail,
            ProgressUpdate(
                'subtract',
                window_count,
                window_count,
                'windows',
                status='completed' if scenes else 'skipped',
                detail='' if scenes else 'No matching references',
            ),
        )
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
            is_aggressive=self.is_aggressive,
        )


def cancel(
    audio: Audio,
    sample_rate: int,
    references: Sequence[str | Path | ReferenceTracks] = (),
    *,
    filter_taps: int = 64,
    is_aggressive: bool = False,
) -> CancellationResult:
    """
    NumPy 波形を1回だけ処理し、参照ファイルを閉じて結果を返す。

    Args:
        audio (Audio): float32 の入力波形
        sample_rate (int): 入力のサンプルレート
        references (Sequence[str | Path | ReferenceTracks]): 参照ファイルの一覧
        filter_taps (int): 参照位置の配合を推定する区間長の基準サンプル数
        is_aggressive (bool): 残す声への影響を許容し、参照成分の除去を優先するか

    Returns:
        CancellationResult: 出力波形と処理情報
    """

    with Canceller(references, filter_taps=filter_taps, is_aggressive=is_aggressive) as canceller:
        return canceller.cancel(audio, sample_rate)


def cancel_file(
    input_path: str | Path,
    output_path: str | Path,
    references: Sequence[str | Path | ReferenceTracks] = (),
    *,
    overwrite: bool = False,
    filter_taps: int = 64,
    is_aggressive: bool = False,
) -> CancellationResult:
    """
    音声ファイルを1回だけ処理し、float32 WAV と処理情報を返す。

    Args:
        input_path (str | Path): 処理対象の音声
        output_path (str | Path): 出力 WAV の保存先
        references (Sequence[str | Path | ReferenceTracks]): 参照ファイルの一覧
        overwrite (bool): 既存の出力ファイルを置き換えるか
        filter_taps (int): 参照位置の配合を推定する区間長の基準サンプル数
        is_aggressive (bool): 残す声への影響を許容し、参照成分の除去を優先するか

    Returns:
        CancellationResult: 保存先と処理情報
    """

    with Canceller(references, filter_taps=filter_taps, is_aggressive=is_aggressive) as canceller:
        return canceller.cancel_file(input_path, output_path, overwrite=overwrite)

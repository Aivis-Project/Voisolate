"""前後の波形一致から参照の対応範囲を決め、連続するシーンとして配置する。"""

from collections.abc import Callable
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from itertools import pairwise
from threading import Event

import numpy as np
from numpy.typing import NDArray
from scipy import fft, signal
from scipy.ndimage import uniform_filter1d

from voisolate.audio import Audio, AudioSource
from voisolate.matching import Alignment, ReferenceCandidate, ReferenceIndex, WaveformAlignment
from voisolate.progress import DetailedProgressCallback, ProgressUpdate, report_progress


@dataclass(frozen=True, slots=True)
class AlignmentAnchor:
    """入力の短区間から独立に確認した参照位置。"""

    input_seconds: float
    reference_index: int
    alignment: Alignment


@dataclass(slots=True)
class ReferenceTrack:
    """同じ時間対応を支持する観測と、その対応の精密な位置合わせ。"""

    reference_index: int
    offset_seconds: float
    rate_ratio: float
    anchors: list[AlignmentAnchor]
    channel_mapping: NDArray[np.float64] | None = None


@dataclass(frozen=True, slots=True)
class TimelineMatch:
    """入力上の連続範囲と、その範囲で使う参照への時間対応。"""

    start_sample: int
    stop_sample: int
    reference_index: int
    offset_seconds: float
    rate_ratio: float


@dataclass(frozen=True, slots=True)
class MatchedScene:
    """同じ抜粋が続く範囲と、その中にある短い時間調整。"""

    start_sample: int
    stop_sample: int
    matches: tuple[TimelineMatch, ...]


class TimelineAlignment:
    """
    参照を検索してシーンの対応範囲を確定し、減算の成否に依存しない時間対応を作る。

    短区間で観測した位置を前後の区間と照合し、同じ参照が続く範囲を確定します。
    シーン内の小さな時刻調整もまとめて求め、重なった声で局所的な一致が弱くなる区間をつなぎます。
    """

    @staticmethod
    def collect(
        source: AudioSource,
        references: list[AudioSource],
        index: ReferenceIndex,
        progress: Callable[[float], None] | None = None,
        *,
        executor: ThreadPoolExecutor | None = None,
        on_progress_detail: DetailedProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> list[AlignmentAnchor]:
        """
        入力全体を検索し、複数の波形一致から確認できた時間対応を集める。

        Args:
            source (AudioSource): 入力音声
            references (list[AudioSource]): 参照音声の一覧
            index (ReferenceIndex): 参照音声の検索用特徴
            progress (Callable[[float], None] | None): この処理の進捗率を受け取る関数
            executor (ThreadPoolExecutor | None): 同じ検索窓の候補を検証する実行先 (None なら直列)
            on_progress_detail (DetailedProgressCallback | None): 検索窓と候補の完了数を受け取る通知先
            cancel_event (Event | None): 割り込み後の処理を高コストな処理単位の間で停止する通知

        Returns:
            list[AlignmentAnchor]: 減算の採否とは独立に確認した時間対応
        """

        anchors: list[AlignmentAnchor] = []
        recent: list[AlignmentAnchor] = []
        rate = source.sample_rate
        starts = range(0, source.frames, max(1, round(rate * 2.5)))
        report_progress(on_progress_detail, ProgressUpdate('search', total=len(starts), unit='windows'))
        # 5秒ずつ重ねて観測し、シーンの始まりと終わりが検索窓の境界へ重なっても拾えるようにする
        for window_index, first in enumerate(starts):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError
            stop = min(source.frames, first + rate * 5)
            # 短い場面が混ざると5秒全体の検索特徴が変わるため、先頭の3秒でも位置を観測する
            # どちらも参照位置を集めるための観測であり、減算範囲は後からシーン全体で決める
            segments = [(first, stop)]
            if stop - first > rate * 3:
                segments.append((first, first + rate * 3))
            for segment_first, segment_stop in segments:
                target = source.read(segment_first, segment_stop)
                position = segment_first / rate
                query = index.extract(source, position, len(target) / rate, cancel_event=cancel_event)
                candidates = index.search(query, cancel_event=cancel_event)
                # 検索特徴が追加された声に隠れても、直近の対応から進めた位置を波形で探す
                for anchor in reversed(recent):
                    expected = (
                        anchor.alignment.start_seconds + (position - anchor.input_seconds) * anchor.alignment.rate_ratio
                    )
                    candidates.insert(0, ReferenceCandidate(anchor.reference_index, expected, 1.0))

                def refine_candidate(candidate: ReferenceCandidate) -> list[Alignment | None]:
                    """
                    独立した読み出し位置で、候補の全チャンネルの時間対応を求める。

                    Args:
                        candidate (ReferenceCandidate): 波形で一致を確認する検索候補

                    Returns:
                        list[Alignment | None]: 全体と、必要なら各参照チャンネルの対応
                    """

                    if cancel_event is not None and cancel_event.is_set():
                        raise CancelledError
                    with references[candidate.reference_index].reopen() as reference:
                        alignments = [WaveformAlignment.refine(target, rate, reference, candidate)]
                        # 参照を少ないチャンネルへ混ぜた入力では、元のチャンネルごとに時刻調整が異なる場合がある
                        ## 全チャンネルで最も強い一致だけを使うと、別のチャンネルに残る有効な位置が失われる
                        if reference.channels > source.channels:
                            for channel in range(reference.channels):
                                if cancel_event is not None and cancel_event.is_set():
                                    raise CancelledError
                                alignments.append(
                                    WaveformAlignment.refine(
                                        target, rate, reference, candidate, reference_channel=channel
                                    )
                                )
                        return alignments

                detail = f'Position: {position:.2f}s · Window: {len(target) / rate:.2f}s'
                report_progress(
                    on_progress_detail,
                    ProgressUpdate('search', 0, len(candidates), 'candidates', 'Verify candidates', detail),
                )
                results: list[list[Alignment | None]] = [[] for _ in candidates]
                # 完了数はすぐ通知し、候補の採否は入力順で判定して直近の一致を引き継ぐ
                if executor is None:
                    for candidate_index, candidate in enumerate(candidates):
                        results[candidate_index] = refine_candidate(candidate)
                        report_progress(
                            on_progress_detail,
                            ProgressUpdate(
                                'search',
                                candidate_index + 1,
                                len(candidates),
                                'candidates',
                                'Verify candidates',
                                detail,
                            ),
                        )
                else:
                    futures = {
                        executor.submit(refine_candidate, candidate): candidate_index
                        for candidate_index, candidate in enumerate(candidates)
                    }
                    try:
                        for completed, future in enumerate(as_completed(futures), 1):
                            results[futures[future]] = future.result()
                            report_progress(
                                on_progress_detail,
                                ProgressUpdate(
                                    'search', completed, len(candidates), 'candidates', 'Verify candidates', detail
                                ),
                            )
                    except BaseException:
                        if cancel_event is not None:
                            cancel_event.set()
                        for future in futures:
                            future.cancel()
                        raise
                report_progress(
                    on_progress_detail,
                    ProgressUpdate(
                        'search',
                        len(candidates),
                        len(candidates),
                        'candidates',
                        'Verify candidates',
                        detail,
                        'completed',
                    ),
                )
                found: list[AlignmentAnchor] = []
                for candidate, alignments in zip(candidates, results):
                    # 位置を確認したチャンネルだけに参照を絞らず、減算では元の全チャンネルを使う
                    for alignment in alignments:
                        if alignment is None:
                            continue
                        # 同じ位置へ収束した検索候補は、1つの観測にまとめる
                        if any(
                            anchor.reference_index == candidate.reference_index
                            and abs(anchor.alignment.start_seconds - alignment.start_seconds) <= 0.001
                            and abs(anchor.alignment.rate_ratio - alignment.rate_ratio) * len(target) / rate <= 0.001
                            for anchor in found
                        ):
                            continue
                        found.append(AlignmentAnchor(position, candidate.reference_index, alignment))
                anchors.extend(found)
                # 近い時刻調整は同じ候補の周辺探索で拾い、継続候補には直近の別シーンを2つ残す
                for anchor in sorted(found, key=lambda item: item.alignment.correlation):
                    recent = [
                        previous
                        for previous in recent
                        if previous.reference_index != anchor.reference_index
                        or abs(
                            previous.alignment.start_seconds
                            + (position - previous.input_seconds) * previous.alignment.rate_ratio
                            - anchor.alignment.start_seconds
                        )
                        > 0.2
                    ]
                    recent.insert(0, anchor)
                    recent = recent[:2]
            if progress is not None:
                progress(min(1.0, (first + rate * 2.5) / source.frames))
            report_progress(on_progress_detail, ProgressUpdate('search', window_index + 1, len(starts), 'windows'))
        report_progress(
            on_progress_detail, ProgressUpdate('search', len(starts), len(starts), 'windows', status='completed')
        )
        return anchors

    @staticmethod
    def consolidate(anchors: list[AlignmentAnchor]) -> list[ReferenceTrack]:
        """
        同じ時間対応を支持する観測をまとめ、明瞭な一致に重みを置いて位置を求める。

        Args:
            anchors (list[AlignmentAnchor]): 短区間で確認した参照位置

        Returns:
            list[ReferenceTrack]: 前後へ延ばして対応範囲を調べる参照位置
        """

        groups: list[list[AlignmentAnchor]] = []
        for anchor in sorted(anchors, key=lambda item: item.alignment.correlation, reverse=True):
            group = next(
                (
                    items
                    for items in groups
                    if items[0].reference_index == anchor.reference_index
                    and abs(
                        items[0].alignment.start_seconds
                        + (anchor.input_seconds - items[0].input_seconds) * items[0].alignment.rate_ratio
                        - anchor.alignment.start_seconds
                    )
                    < 0.003
                    and abs(items[0].alignment.rate_ratio - anchor.alignment.rate_ratio) < 2e-5
                ),
                None,
            )
            if group is None:
                groups.append([anchor])
            else:
                group.append(anchor)
        tracks: list[ReferenceTrack] = []
        for group in groups:
            # シーンを前後へ延ばす根拠として、少なくとも1回は明瞭に一致した候補を使う
            if max(anchor.alignment.correlation for anchor in group) < 0.2:
                continue
            ordered = sorted(
                group,
                key=lambda anchor: anchor.alignment.start_seconds - anchor.input_seconds * anchor.alignment.rate_ratio,
            )
            weights = np.cumsum([anchor.alignment.correlation**2 for anchor in ordered])
            anchor = ordered[int(np.searchsorted(weights, weights[-1] / 2))]
            offset = anchor.alignment.start_seconds - anchor.input_seconds * anchor.alignment.rate_ratio
            ratio = anchor.alignment.rate_ratio
            # 時間伸縮を観測済みなら、離れた区間の参照位置を使って速度と開始位置を求め直す
            ## 1つの短区間で測った速度の誤差をシーン全体へ延ばすと、末尾で別の対応へ切り替わってしまう
            times = np.asarray([item.input_seconds for item in group])
            if ratio != 1.0 and np.ptp(times) > 0:
                positions = np.asarray([item.alignment.start_seconds for item in group])
                slope, intercept = np.polyfit(
                    times, positions - times, 1, w=np.asarray([item.alignment.correlation for item in group])
                )
                # 短区間で検証した時間伸縮の範囲内で、複数区間に共通する対応を採用する
                if abs(slope) <= 0.002:
                    ratio = 1 + float(slope)
                    offset = float(intercept)
            tracks.append(
                ReferenceTrack(
                    anchor.reference_index,
                    offset,
                    ratio,
                    group,
                )
            )
        return tracks

    @staticmethod
    def choose_path(scores: NDArray[np.float64], *, has_absence: bool = False) -> NDArray[np.int32]:
        """
        前後の一致をまとめ、不要な切り替わりを抑えた参照の経路を求める。

        Args:
            scores (NDArray[np.float64]): 候補、時刻の順に並ぶ波形の一致度
            has_absence (bool): 最初の候補を「参照なし」として扱うか

        Returns:
            NDArray[np.int32]: 各時刻で使う候補の添字
        """

        count, frames = scores.shape
        parents = np.zeros((frames, count), dtype=np.int32)
        accumulated = scores[:, 0].copy()
        # シーンの途中の弱い一致は前後で補い、参照の開始にはまとまった一致を必要とする
        transition = 0.5
        if has_absence is True:
            accumulated[1:] -= transition
        for index in range(1, frames):
            best = int(np.argmax(accumulated))
            change = accumulated[best] - transition
            parents[index] = np.where(accumulated >= change, np.arange(count), best)
            previous_best = accumulated[best]
            if has_absence is True:
                parents[index, 0] = best
            accumulated = scores[:, index] + np.maximum(accumulated, change)
            # 対応なしへ戻る切り替えは費用を0とし、実際の終端では減算を終了できるようにする
            if has_absence is True:
                accumulated[0] = scores[0, index] + previous_best
        path = np.empty(frames, dtype=np.int32)
        path[-1] = np.argmax(accumulated)
        for index in range(frames - 1, 0, -1):
            path[index - 1] = parents[index, path[index]]
        return path

    @staticmethod
    def correlations(
        target: Audio,
        reference: Audio,
        sample_rate: int,
        channel_mapping: NDArray[np.float64] | None,
        *,
        is_fine: bool = False,
    ) -> NDArray[np.float64]:
        """
        発話を含む帯域の波形対応を、短い時間間隔で測る。

        Args:
            target (Audio): 入力区間
            reference (Audio): 時間対応を合わせた参照区間
            sample_rate (int): 両波形のサンプルレート
            channel_mapping (NDArray[np.float64] | None): 明瞭な一致から得たチャンネル間の対応
            is_fine (bool): シーン内の短い時刻調整を調べるか

        Returns:
            NDArray[np.float64]: 0.25秒ごと、または細かい調整用の0.05秒ごとの一致度
        """

        sos = np.asarray(
            signal.butter(4, [100, min(8000, sample_rate * 0.45)], fs=sample_rate, btype='bandpass', output='sos'),
            dtype=np.float64,
        )
        # 最後の読み出しが数サンプルでも比較できるよう、端の反射に使う長さを実際の波形長に収める
        padding = min(3 * (2 * len(sos) + 1), len(target) - 1)
        target_band = signal.sosfiltfilt(sos, target.astype(np.float64), axis=0, padlen=padding)
        reference_band = signal.sosfiltfilt(sos, reference.astype(np.float64), axis=0, padlen=padding)
        step = max(1, round(sample_rate * (0.05 if is_fine is True else 0.25)))
        starts = np.arange(0, len(target), step)
        # シーンの位置が決まった後は、左右チャンネルと極性の関係も同じ一致を支持するか確かめる
        if channel_mapping is not None:
            reference_band = reference_band @ channel_mapping
            cross = np.sum(target_band * reference_band, axis=1)
            power = np.sum(reference_band**2, axis=1)
            target_power = np.sum(target_band**2, axis=1)
            if is_fine is True:
                width = max(1, round(sample_rate * 0.1))
                cross = uniform_filter1d(cross, width)[starts]
                power = uniform_filter1d(power, width)[starts]
                target_power = uniform_filter1d(target_power, width)[starts]
            else:
                cross = np.add.reduceat(cross, starts)
                power = np.add.reduceat(power, starts)
                target_power = np.add.reduceat(target_power, starts)
            return np.maximum(0, cross / np.sqrt(np.maximum(power * target_power, 1e-20)))
        # 初回はチャンネル構成や極性が分からないため、各組み合わせの最も強い相関を使う
        target_power = np.add.reduceat(target_band**2, starts, axis=0)
        reference_power = np.add.reduceat(reference_band**2, starts, axis=0)
        scores = np.zeros(len(starts), dtype=np.float64)
        for channel in range(reference.shape[1]):
            cross = np.add.reduceat(reference_band[:, channel, None] * target_band, starts, axis=0)
            correlation = np.max(
                np.abs(cross) / np.sqrt(np.maximum(reference_power[:, channel, None] * target_power, 1e-20)), axis=1
            )
            scores = np.maximum(scores, correlation)
        return scores

    @classmethod
    def observe(
        cls,
        source: AudioSource,
        reference: AudioSource,
        track: ReferenceTrack,
        first: int,
        stop: int,
        *,
        is_fine: bool = False,
        executor: ThreadPoolExecutor | None = None,
        on_progress_detail: DetailedProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> NDArray[np.float64]:
        """
        指定した時間対応を一定量ずつ読み、対応範囲の一致度だけを保持する。

        Args:
            source (AudioSource): 入力音声
            reference (AudioSource): この対応が指す参照音声
            track (ReferenceTrack): 調べる時間対応
            first (int): 入力の開始サンプル
            stop (int): 入力の終了サンプル
            is_fine (bool): シーン内の短い時刻調整を調べるか
            executor (ThreadPoolExecutor | None): 独立した30秒区間を比較する実行先 (None なら直列)
            on_progress_detail (DetailedProgressCallback | None): 比較済み区間数の通知先
            cancel_event (Event | None): 割り込み後の処理を30秒区間の間で停止する通知

        Returns:
            NDArray[np.float64]: 指定範囲の一致度
        """

        rate = source.sample_rate
        step = max(1, round(rate * (0.05 if is_fine is True else 0.25)))
        chunk_length = step * max(1, round(rate * 30 / step))
        positions = range(first, stop, chunk_length)
        chunks = [np.empty(0, dtype=np.float64) for _ in positions]
        detail = f'Range: {first / rate:.2f}–{stop / rate:.2f}s'
        report_progress(
            on_progress_detail, ProgressUpdate('align', 0, len(positions), 'blocks', 'Compare audio', detail)
        )

        def observe_chunk(position: int) -> NDArray[np.float64]:
            """
            区間ごとのフィルタ境界を保ち、独立した読み出し元で一致度を求める。

            Args:
                position (int): 比較する30秒区間の開始サンプル

            Returns:
                NDArray[np.float64]: 区間内の各観測点での一致度
            """

            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError
            with source.reopen() as target_source, reference.reopen() as reference_source:
                last = min(stop, position + chunk_length)
                target = target_source.read(position, last)
                aligned = WaveformAlignment.sample(
                    reference_source,
                    track.offset_seconds + position / rate * track.rate_ratio,
                    len(target),
                    rate,
                    track.rate_ratio,
                )
                return cls.correlations(target, aligned, rate, track.channel_mapping, is_fine=is_fine)

        # 長尺でも元波形を常駐させず、入力と参照を最大30秒ずつ比較する
        if executor is None or len(positions) == 1:
            for index, position in enumerate(positions):
                chunks[index] = observe_chunk(position)
                report_progress(
                    on_progress_detail,
                    ProgressUpdate('align', index + 1, len(positions), 'blocks', 'Compare audio', detail),
                )
        else:
            futures = {executor.submit(observe_chunk, position): index for index, position in enumerate(positions)}
            try:
                for completed, future in enumerate(as_completed(futures), 1):
                    chunks[futures[future]] = future.result()
                    report_progress(
                        on_progress_detail,
                        ProgressUpdate('align', completed, len(positions), 'blocks', 'Compare audio', detail),
                    )
            except BaseException:
                if cancel_event is not None:
                    cancel_event.set()
                for future in futures:
                    future.cancel()
                raise
        report_progress(
            on_progress_detail,
            ProgressUpdate('align', len(positions), len(positions), 'blocks', 'Compare audio', detail, 'completed'),
        )
        return np.concatenate(chunks)

    @staticmethod
    def refine_boundary(
        source: AudioSource,
        references: list[AudioSource],
        left: ReferenceTrack | None,
        right: ReferenceTrack | None,
        position: int,
        minimum: int,
        maximum: int,
    ) -> int:
        """
        境界の前後の参照予測を比較し、短区間へ丸めた境界を元の波形上で詰める。

        Args:
            source (AudioSource): 入力音声
            references (list[AudioSource]): 参照音声の一覧
            left (ReferenceTrack | None): 境界より前の対応 (参照がなければ None)
            right (ReferenceTrack | None): 境界より後の対応 (参照がなければ None)
            position (int): 短区間の一致から求めた境界
            minimum (int): 左隣の境界を越えない探索下限
            maximum (int): 右隣の境界を越えない探索上限

        Returns:
            int: 前後の参照で残差が最も小さくなる切り替え位置
        """

        rate = source.sample_rate
        if left is None or right is None:
            track = right if left is None else left
            if track is None or track.channel_mapping is None:
                return position
            # フェードの端を相関の閾値で切らず、急な開始・停止と音量が直線的に変わる場合を同じ波形で比較する
            # どちらも境界と音量の2変数だけを求め、残差が小さい方の実際の端を採る
            first, stop = max(minimum, position - rate), min(maximum, position + rate)
            if stop <= first:
                return position
            target = source.read(first, stop).astype(np.float64)
            aligned = (
                WaveformAlignment.sample(
                    references[track.reference_index],
                    track.offset_seconds + first / rate * track.rate_ratio,
                    len(target),
                    rate,
                    track.rate_ratio,
                ).astype(np.float64)
                @ track.channel_mapping
            )
            times = np.arange(len(target), dtype=np.float64) / rate
            boundaries = np.arange(len(target) + 1, dtype=np.float64) / rate
            weighted_target, weighted_reference = target, aligned
            boundary = 0
            for iteration in range(3):
                cross = np.sum(weighted_target * weighted_reference, axis=1)
                power = np.sum(weighted_reference**2, axis=1)
                cross_sum = np.r_[0.0, np.cumsum(cross)]
                cross_time_sum = np.r_[0.0, np.cumsum(cross * times)]
                power_sum = np.r_[0.0, np.cumsum(power)]
                power_time_sum = np.r_[0.0, np.cumsum(power * times)]
                power_time_squared_sum = np.r_[0.0, np.cumsum(power * times**2)]
                if left is None:
                    cross_sum = cross_sum[-1] - cross_sum
                    cross_time_sum = cross_time_sum[-1] - cross_time_sum
                    power_sum = power_sum[-1] - power_sum
                    power_time_sum = power_time_sum[-1] - power_time_sum
                    power_time_squared_sum = power_time_squared_sum[-1] - power_time_squared_sum
                    fade_cross = cross_time_sum - boundaries * cross_sum
                else:
                    fade_cross = boundaries * cross_sum - cross_time_sum
                fade_power = np.maximum(
                    boundaries**2 * power_sum - 2 * boundaries * power_time_sum + power_time_squared_sum, 1e-20
                )
                # 各境界で最適な倍率を解いたときの残差減少量を、積算から求める
                step_improvement = np.maximum(cross_sum, 0) ** 2 / np.maximum(power_sum, 1e-20)
                fade_improvement = np.maximum(fade_cross, 0) ** 2 / fade_power
                boundary = int(np.argmax(np.maximum(step_improvement, fade_improvement)))
                if iteration == 2:
                    break
                # 仮の境界と音量から残差を求め、次の比較では重なった声の強い帯域を軽くする
                if step_improvement[boundary] >= fade_improvement[boundary]:
                    is_active = times >= boundaries[boundary] if left is None else times < boundaries[boundary]
                    gain = max(cross_sum[boundary], 0) / max(power_sum[boundary], 1e-20)
                    envelope = is_active * gain
                else:
                    distance = times - boundaries[boundary] if left is None else boundaries[boundary] - times
                    slope = max(fade_cross[boundary], 0) / fade_power[boundary]
                    envelope = np.maximum(distance, 0) * slope
                residual = target - aligned * envelope[:, None]
                spectrum_power = np.sum(np.abs(fft.rfft(residual, axis=0)) ** 2, axis=1)
                # 80Hz幅で帯域の重みを平滑化し、特定の倍音だけへ境界を合わせる自由度を抑える
                spectrum_power = uniform_filter1d(spectrum_power, max(1, round(80 * len(target) / rate)))
                noise_floor = max(float(np.median(spectrum_power)) * 0.01, 1e-12)
                weights = 1 / np.maximum(spectrum_power, noise_floor) ** 0.25
                weighted_target = np.asarray(
                    fft.irfft(np.asarray(fft.rfft(target, axis=0)) * weights[:, None], n=len(target), axis=0)
                )
                weighted_reference = np.asarray(
                    fft.irfft(np.asarray(fft.rfft(aligned, axis=0)) * weights[:, None], n=len(target), axis=0)
                )
            return first + boundary
        margin = max(1, round(rate * 0.25))
        first, stop = max(minimum, position - margin), min(maximum, position + margin)
        if stop <= first:
            return position
        target = source.read(first, stop).astype(np.float64)
        errors: list[NDArray[np.float64]] = []
        for track, is_left in ((left, True), (right, False)):
            if track is None:
                errors.append(np.sum(target**2, axis=1))
                continue
            if track.channel_mapping is None:
                return position
            # 境界を含まない側から音量を求め、前後の音が混ざる場所にも同じ倍率を適用する
            fit_first, fit_stop = (
                (max(minimum, first - margin * 2), first)
                if is_left is True
                else (stop, min(maximum, stop + margin * 2))
            )
            if fit_stop <= fit_first:
                return position
            reference = references[track.reference_index]
            fit = (
                WaveformAlignment.sample(
                    reference,
                    track.offset_seconds + fit_first / rate * track.rate_ratio,
                    fit_stop - fit_first,
                    rate,
                    track.rate_ratio,
                ).astype(np.float64)
                @ track.channel_mapping
            )
            gain = max(
                0.0,
                float(np.sum(fit * source.read(fit_first, fit_stop)) / max(float(np.sum(fit**2)), 1e-20)),
            )
            aligned = (
                WaveformAlignment.sample(
                    reference,
                    track.offset_seconds + first / rate * track.rate_ratio,
                    len(target),
                    rate,
                    track.rate_ratio,
                ).astype(np.float64)
                @ track.channel_mapping
            )
            errors.append(np.sum((target - aligned * gain) ** 2, axis=1))
        # 左の対応を延ばした場合と右へ切り替えた場合の差を積算し、波形上の最小点を選ぶ
        cost = np.r_[0.0, np.cumsum(errors[0] - errors[1])]
        return first + int(np.argmin(cost))

    @classmethod
    def locate(
        cls,
        source: AudioSource,
        references: list[AudioSource],
        anchors: list[AlignmentAnchor],
        progress: Callable[[float], None] | None = None,
        *,
        executor: ThreadPoolExecutor | None = None,
        on_progress_detail: DetailedProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> list[MatchedScene]:
        """
        観測した参照位置を前後へ延ばし、入力全体のシーンと細かい時間対応を確定する。

        Args:
            source (AudioSource): 入力音声
            references (list[AudioSource]): 参照音声の一覧
            anchors (list[AlignmentAnchor]): 入力全体から独立に集めた位置の観測
            progress (Callable[[float], None] | None): この処理の進捗率を受け取る関数
            executor (ThreadPoolExecutor | None): 独立した音声区間を比較する実行先 (None なら直列)
            on_progress_detail (DetailedProgressCallback | None): 位置合わせの処理数を受け取る通知先
            cancel_event (Event | None): 割り込み後の処理を高コストな処理単位の間で停止する通知

        Returns:
            list[MatchedScene]: 入力の時刻順に並ぶ、連続したシーンの対応
        """

        report_progress(on_progress_detail, ProgressUpdate('align', detail='Group matching positions'))
        tracks = cls.consolidate(anchors)
        if len(tracks) == 0:
            report_progress(
                on_progress_detail, ProgressUpdate('align', detail='No matching references', status='skipped')
            )
            return []
        groups: list[list[int]] = []
        for index in np.argsort([track.offset_seconds for track in tracks]).tolist():
            track = tracks[index]
            group = next(
                (
                    items
                    for items in groups
                    if tracks[items[0]].reference_index == track.reference_index
                    and abs(tracks[items[0]].offset_seconds - track.offset_seconds) < 0.2
                    and abs(tracks[items[0]].rate_ratio - track.rate_ratio) < 2e-5
                ),
                None,
            )
            if group is None:
                groups.append([index])
            else:
                group.append(index)
        rate = source.sample_rate
        block = max(1, round(rate * 0.25))
        block_count = (source.frames + block - 1) // block
        scores = np.zeros((len(tracks), block_count), dtype=np.float64)
        for group_index, group in enumerate(groups):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError
            report_progress(
                on_progress_detail,
                ProgressUpdate('align', detail=f'Compare reference group {group_index + 1}/{len(groups)}'),
            )
            times = [anchor.input_seconds for index in group for anchor in tracks[index].anchors]
            first_time, last_time = min(times), max(times)
            other_times = [
                anchor.input_seconds
                for index, track in enumerate(tracks)
                if index not in group
                for anchor in track.anchors
                if anchor.alignment.correlation >= 0.2
            ]
            # 同じ対応を延ばす範囲は、前後で別シーンを確認できた場所までに絞る
            before = max((time for time in other_times if time < first_time), default=0.0)
            after = min((time + 5 for time in other_times if time > last_time), default=source.frames / rate)
            first = max(0, int(before * rate) // block * block)
            stop = min(source.frames, int(np.ceil(after * rate / block)) * block)
            for index in group:
                track = tracks[index]
                reference = references[track.reference_index]
                initial_scores = cls.observe(
                    source,
                    reference,
                    track,
                    first,
                    stop,
                    executor=executor,
                    on_progress_detail=on_progress_detail,
                    cancel_event=cancel_event,
                )
                selected: list[int] = []
                corrections: list[tuple[float, float]] = []
                # 強い一致を元レートで合わせ直し、弱い発話区間だけから生じた位置の誤差を除く
                for local_index in np.argsort(initial_scores)[::-1].tolist():
                    if initial_scores[local_index] < 0.2 or len(selected) >= 8:
                        break
                    if any(abs(local_index - previous) < 2 for previous in selected):
                        continue
                    selected.append(local_index)
                    position = first + local_index * block
                    target = source.read(position, min(stop, position + block))
                    aligned = WaveformAlignment.sample(
                        reference,
                        track.offset_seconds + (position - 16) / rate * track.rate_ratio,
                        len(target) + 32,
                        rate,
                        track.rate_ratio,
                    )
                    correction, confidence = WaveformAlignment.correlate(target, aligned)
                    corrections.append(((correction - 16) / rate * track.rate_ratio, confidence**2))
                if len(corrections) > 0:
                    corrections.sort()
                    weights = np.cumsum([weight for _, weight in corrections])
                    track.offset_seconds += corrections[int(np.searchsorted(weights, weights[-1] / 2))][0]
                # 明瞭な一致からチャンネル関係を求め、声の偶然相関や反対の極性をシーンの継続と誤認しにくくする
                covariance = np.zeros((reference.channels, reference.channels), dtype=np.float64)
                cross = np.zeros((reference.channels, source.channels), dtype=np.float64)
                for local_index in selected:
                    position = first + local_index * block
                    target = source.read(position, min(stop, position + block)).astype(np.float64)
                    aligned = WaveformAlignment.sample(
                        reference,
                        track.offset_seconds + position / rate * track.rate_ratio,
                        len(target),
                        rate,
                        track.rate_ratio,
                    ).astype(np.float64)
                    weight = initial_scores[local_index] ** 2 / max(float(np.sum(aligned**2)), 1e-20)
                    covariance += aligned.T @ aligned * weight
                    cross += aligned.T @ target * weight
                if len(selected) > 0:
                    # 似た参照の差分へ大きな係数を割り当てると、別の区間では一致する波形まで打ち消してしまう
                    ## チャンネル間の減算は許しつつ、係数を解く行列の条件数を最大11に抑える
                    ridge = max(float(np.trace(covariance)) * 0.1, 1e-12)
                    track.channel_mapping = np.linalg.solve(covariance + np.eye(reference.channels) * ridge, cross)
                observations = cls.observe(
                    source,
                    reference,
                    track,
                    first,
                    stop,
                    executor=executor,
                    on_progress_detail=on_progress_detail,
                    cancel_event=cancel_event,
                )
                scores[index, first // block : first // block + len(observations)] = observations**2
            if progress is not None:
                progress((group_index + 1) / (len(groups) * 2))
        # 対応なしも含めた比較を入力全体で行い、前後の一致を使って減算範囲を決める
        group_scores = np.stack([np.max(scores[group], axis=0) for group in groups])
        path = cls.choose_path(np.concatenate((np.full((1, block_count), 0.06**2), group_scores)), has_absence=True)
        boundaries = np.r_[0, np.flatnonzero(np.diff(path)) + 1, len(path)].tolist()
        sample_boundaries = [min(source.frames, boundary * block) for boundary in boundaries]
        report_progress(
            on_progress_detail, ProgressUpdate('align', 0, len(boundaries) - 2, 'boundaries', 'Refine boundaries')
        )
        for boundary_index in range(1, len(boundaries) - 1):
            boundary = boundaries[boundary_index]
            left_group = int(path[boundary - 1])
            right_group = int(path[boundary])
            left = None
            right = None
            if left_group > 0:
                candidates = groups[left_group - 1]
                left = tracks[max(candidates, key=lambda index: scores[index, boundary - 1])]
            if right_group > 0:
                candidates = groups[right_group - 1]
                right = tracks[max(candidates, key=lambda index: scores[index, boundary])]
            sample_boundaries[boundary_index] = cls.refine_boundary(
                source,
                references,
                left,
                right,
                boundary * block,
                sample_boundaries[boundary_index - 1],
                sample_boundaries[boundary_index + 1],
            )
            report_progress(
                on_progress_detail,
                ProgressUpdate('align', boundary_index, len(boundaries) - 2, 'boundaries', 'Refine boundaries'),
            )
        scenes: list[MatchedScene] = []
        for scene_index, (first_block, _) in enumerate(pairwise(boundaries)):
            report_progress(
                on_progress_detail,
                ProgressUpdate('align', detail=f'Align scene {scene_index + 1}/{len(boundaries) - 1}'),
            )
            if path[first_block] == 0:
                continue
            group = groups[int(path[first_block]) - 1]
            first, stop = sample_boundaries[scene_index], sample_boundaries[scene_index + 1]
            if stop <= first:
                continue
            fine_scores = np.stack(
                [
                    cls.observe(
                        source,
                        references[tracks[index].reference_index],
                        tracks[index],
                        first,
                        stop,
                        is_fine=True,
                        executor=executor,
                        on_progress_detail=on_progress_detail,
                        cancel_event=cancel_event,
                    )
                    ** 2
                    for index in group
                ]
            )
            fine_path = cls.choose_path(fine_scores)
            fine_boundaries = np.r_[0, np.flatnonzero(np.diff(fine_path)) + 1, len(fine_path)].tolist()
            matches: list[TimelineMatch] = []
            step = max(1, round(rate * 0.05))
            fine_samples = [min(stop, first + boundary * step) for boundary in fine_boundaries]
            report_progress(
                on_progress_detail,
                ProgressUpdate('align', 0, len(fine_boundaries) - 2, 'boundaries', 'Refine scene boundaries'),
            )
            for boundary_index in range(1, len(fine_boundaries) - 1):
                boundary = fine_boundaries[boundary_index]
                left = tracks[group[int(fine_path[boundary - 1])]]
                right = tracks[group[int(fine_path[boundary])]]
                fine_samples[boundary_index] = cls.refine_boundary(
                    source,
                    references,
                    left,
                    right,
                    first + boundary * step,
                    fine_samples[boundary_index - 1],
                    fine_samples[boundary_index + 1],
                )
                report_progress(
                    on_progress_detail,
                    ProgressUpdate(
                        'align', boundary_index, len(fine_boundaries) - 2, 'boundaries', 'Refine scene boundaries'
                    ),
                )
            # 減算範囲は保ったまま、場面内での短い遅延調整を参照の時間対応として記録する
            for match_index, (start_index, _) in enumerate(pairwise(fine_boundaries)):
                match_first, match_stop = fine_samples[match_index], fine_samples[match_index + 1]
                if match_stop <= match_first:
                    continue
                track = tracks[group[int(fine_path[start_index])]]
                matches.append(
                    TimelineMatch(
                        match_first,
                        match_stop,
                        track.reference_index,
                        track.offset_seconds,
                        track.rate_ratio,
                    )
                )
            # 確認できた位置をすべて保持し、同時に鳴る量と時刻切替の寄与は減算時に連続値で求める
            ## 短い区間の残差で位置を除外すると、主声の追加だけでシーン全体の参照が切り替わってしまう
            scenes.append(MatchedScene(first, stop, tuple(matches)))
            if progress is not None:
                progress(0.5 + (scene_index + 1) / (2 * (len(boundaries) - 1)))
        report_progress(
            on_progress_detail, ProgressUpdate('align', detail=f'{len(scenes)} matched scenes', status='completed')
        )
        return scenes

    @staticmethod
    def sample(
        scene: MatchedScene,
        references: list[AudioSource],
        first: int,
        stop: int,
        sample_rate: int,
        *,
        should_separate_positions: bool = False,
    ) -> Audio:
        """
        確定したシーンの時間対応から、減算に使う参照の連続波形を取り出す。

        Args:
            scene (MatchedScene): 時間対応を確定したシーン
            references (list[AudioSource]): 参照音声の一覧
            first (int): 入力上の開始サンプル (シーン外の前後余白も指定可能)
            stop (int): 入力上の終了サンプル
            sample_rate (int): 入力のサンプルレート
            should_separate_positions (bool): シーン内で確認した各位置を別チャンネルの参照として取り出すか

        Returns:
            Audio: 接続した参照波形、または各位置をチャンネル方向へ並べた参照波形 (シーン外は0)
        """

        channels = references[scene.matches[0].reference_index].channels
        # 同じシーンの異なる位置が同時に混ざる場合に備え、確認済みの位置を合成せずに取り出す
        if should_separate_positions is True:
            positions = dict.fromkeys(
                (match.reference_index, match.offset_seconds, match.rate_ratio) for match in scene.matches
            )
            parts: list[Audio] = []
            start, last = max(first, scene.start_sample), min(stop, scene.stop_sample)
            for reference_index, offset, ratio in positions:
                part = np.zeros((stop - first, channels), dtype=np.float32)
                if last > start:
                    part[start - first : last - first] = WaveformAlignment.sample(
                        references[reference_index],
                        offset + start / sample_rate * ratio,
                        last - start,
                        sample_rate,
                        ratio,
                    )
                parts.append(part)
            return np.concatenate(parts, axis=1)
        output = np.zeros((stop - first, channels), dtype=np.float32)
        half_fade = max(1, round(sample_rate * 0.005))
        for match in scene.matches:
            start = max(first, scene.start_sample, match.start_sample - half_fade)
            last = min(stop, scene.stop_sample, match.stop_sample + half_fade)
            if last <= start:
                continue
            positions = np.arange(start, last)
            weight = np.ones(last - start, dtype=np.float32)
            # 同じシーン内の時刻補正だけを接続し、シーンの端では対応する側の波形だけを使う
            if match.start_sample > scene.start_sample:
                weight *= np.clip((positions - match.start_sample + half_fade) / (half_fade * 2), 0, 1)
            if match.stop_sample < scene.stop_sample:
                weight *= np.clip((match.stop_sample + half_fade - positions) / (half_fade * 2), 0, 1)
            aligned = WaveformAlignment.sample(
                references[match.reference_index],
                match.offset_seconds + start / sample_rate * match.rate_ratio,
                last - start,
                sample_rate,
                match.rate_ratio,
            )
            output[start - first : last - first] += aligned * weight[:, None]
        return output

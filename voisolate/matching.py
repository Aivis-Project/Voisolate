"""低解像度の特徴で参照を探し、波形で時刻と微小なずれを合わせる。"""

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, CancelledError, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import combinations
from queue import SimpleQueue
from threading import Event
from typing import cast

import numpy as np
import soxr
from scipy import fft, signal

from voisolate.audio import Audio, AudioSource
from voisolate.progress import DetailedProgressCallback, ProgressUpdate, report_progress


@dataclass(frozen=True, slots=True)
class ReferenceCandidate:
    """
    入力窓に似た参照ファイルと、そのファイル内での開始時刻。
    """

    reference_index: int
    start_seconds: float
    similarity: float


@dataclass(frozen=True, slots=True)
class Alignment:
    """
    入力窓から参照音声への、開始時刻と時間の進み方の対応。
    """

    start_seconds: float
    rate_ratio: float
    correlation: float


class ReferenceIndex:
    """
    参照波形を常駐させず、20Hz の帯域特徴から候補区間を検索する。
    """

    ANALYSIS_RATE = 8000
    FEATURE_RATE = 20
    FRAME_LENGTH = 512
    HOP_LENGTH = 400

    def __init__(
        self,
        sources: list[AudioSource],
        *,
        executor: ThreadPoolExecutor | None = None,
        on_progress_detail: DetailedProgressCallback | None = None,
        cancel_event: Event | None = None,
    ) -> None:
        """
        参照ごとの帯域特徴と、検索に使う周波数変換を作る。

        Args:
            sources (list[AudioSource]): 開いている参照音声の一覧
            executor (ThreadPoolExecutor | None): 参照ごとの特徴抽出に使う実行先 (None なら直列)
            on_progress_detail (DetailedProgressCallback | None): 特徴抽出と準備完了の通知先
            cancel_event (Event | None): 割り込み後の処理を高コストな処理単位の間で停止する通知
        """

        # 各参照の特徴だけを保持し、細かい位置合わせでは元の音声を区間読み出しする
        self.features = [np.empty((0, 16), dtype=np.float32) for _ in sources]
        feature_counts = [
            max(1, int(np.ceil(source.frames / source.sample_rate * self.FEATURE_RATE))) for source in sources
        ]
        completed_features = [0] * len(sources)
        updates: SimpleQueue[tuple[int, int]] = SimpleQueue()
        report_progress(on_progress_detail, ProgressUpdate('references', total=len(sources), unit='references'))

        def extract_reference(index: int) -> Audio:
            """
            参照ごとに独立した読み出し元を使い、抽出済みフレーム数を通知する。

            Args:
                index (int): 入力順での参照の位置

            Returns:
                Audio: 参照の検索用特徴
            """

            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError
            with sources[index].reopen() as source:
                return self.extract(
                    source,
                    0,
                    source.frames / source.sample_rate,
                    progress=lambda completed, total: updates.put((index, completed)),
                    cancel_event=cancel_event,
                )

        def report_features() -> None:
            """ワーカーから届いた処理数を呼び出し元のスレッドで集計する。"""

            while not updates.empty():
                index, completed = updates.get_nowait()
                completed_features[index] = completed
                total = sum(feature_counts)
                done = sum(completed_features)
                report_progress(
                    on_progress_detail,
                    ProgressUpdate(
                        'references',
                        done,
                        total,
                        'feature frames',
                        step='Extract features',
                        detail=sources[index].paths[0].name if sources[index].paths else '',
                        status='completed' if done == total else 'running',
                    ),
                )

        # 完了順に通知しても、特徴の配置は入力順へ戻して参照の優先順位を保つ
        if executor is None:
            for index in range(len(sources)):
                self.features[index] = extract_reference(index)
                report_features()
                report_progress(on_progress_detail, ProgressUpdate('references', index + 1, len(sources), 'references'))
        else:
            futures = {executor.submit(extract_reference, index): index for index in range(len(sources))}
            pending = set(futures)
            try:
                while pending:
                    finished, pending = wait(pending, timeout=0.1, return_when=FIRST_COMPLETED)
                    report_features()
                    for future in finished:
                        self.features[futures[future]] = future.result()
                    report_progress(
                        on_progress_detail,
                        ProgressUpdate('references', len(futures) - len(pending), len(sources), 'references'),
                    )
            except BaseException:
                if cancel_event is not None:
                    cancel_event.set()
                for future in pending:
                    future.cancel()
                raise
        # 5秒窓までの相互相関に必要な FFT 長を参照ごとに決め、検索中に使い回す
        self.fft_lengths = [
            cast(int, fft.next_fast_len(len(features) + self.FEATURE_RATE * 5)) for features in self.features
        ]
        self.spectra = [
            np.asarray(fft.rfft(features.astype(np.float64), n=length, axis=0))
            for features, length in zip(self.features, self.fft_lengths)
        ]
        # 窓ごとの平均と分散を積算から求め、音量や一定の音色による一致を弱める
        self.sums = [
            np.pad(np.cumsum(features, axis=0, dtype=np.float64), ((1, 0), (0, 0))) for features in self.features
        ]
        self.squared_sums = [
            np.pad(np.cumsum(np.sum(features.astype(np.float64) ** 2, axis=1)), (1, 0)) for features in self.features
        ]
        report_progress(
            on_progress_detail,
            ProgressUpdate('references', len(sources), len(sources), 'references', status='completed'),
        )

    @classmethod
    def extract(
        cls,
        source: AudioSource,
        start_seconds: float,
        duration_seconds: float,
        *,
        progress: Callable[[int, int], None] | None = None,
        cancel_event: Event | None = None,
    ) -> Audio:
        """
        音声の帯域ごとの対数パワーを、一定の時間間隔で取り出す。

        Args:
            source (AudioSource): 開いている音声
            start_seconds (float): 特徴を求める先頭時刻
            duration_seconds (float): 対象の長さ
            progress (Callable[[int, int], None] | None): 抽出済みフレーム数と全フレーム数の通知先
            cancel_event (Event | None): 割り込み後の処理を30秒区間の間で停止する通知

        Returns:
            Audio: 時間、16帯域の順に並ぶ float32 の特徴
        """

        frame_count = max(1, int(np.ceil(duration_seconds * cls.FEATURE_RATE)))
        features = np.empty((frame_count, 16), dtype=np.float32)
        band_edges = np.geomspace(80, 4000, 17)
        frequencies = np.fft.rfftfreq(cls.FRAME_LENGTH, 1 / cls.ANALYSIS_RATE)
        # 最大30秒ずつ読み、長い参照でも作業波形の大きさを一定に保つ
        for first in range(0, frame_count, cls.FEATURE_RATE * 30):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError
            count = min(cls.FEATURE_RATE * 30, frame_count - first)
            sample_count = (count - 1) * cls.HOP_LENGTH + cls.FRAME_LENGTH
            chunk = source.read_resampled(
                start_seconds + first / cls.FEATURE_RATE - cls.FRAME_LENGTH / (2 * cls.ANALYSIS_RATE),
                sample_count,
                cls.ANALYSIS_RATE,
            )
            _, _, spectrum = signal.spectrogram(
                chunk,
                fs=cls.ANALYSIS_RATE,
                window='hann',
                nperseg=cls.FRAME_LENGTH,
                noverlap=cls.FRAME_LENGTH - cls.HOP_LENGTH,
                axis=0,
                detrend='constant',
                scaling='spectrum',
                mode='complex',
            )
            # ステレオの逆相成分も検索できるよう、チャンネルをパワーへ変換してから足す
            power = np.mean(np.abs(spectrum) ** 2, axis=1)
            for band in range(16):
                selected = (frequencies >= band_edges[band]) & (frequencies < band_edges[band + 1])
                features[first : first + count, band] = np.log10(np.maximum(np.mean(power[selected], axis=0), 1e-12))
            if progress is not None:
                progress(first + count, frame_count)
        # フレーム全体の音量を引き、ダッキングとフェードの影響を小さくする
        features -= np.mean(features, axis=1, keepdims=True)
        return features

    def search(
        self, query: Audio, limit: int = 12, *, cancel_event: Event | None = None
    ) -> list[ReferenceCandidate]:
        """
        入力の帯域特徴から、ファイルごとの似た区間を探す。

        Args:
            query (Audio): 5秒以下の入力窓の帯域特徴
            limit (int): 波形で再確認する候補の最大数
            cancel_event (Event | None): 割り込み後の処理を参照ごとの検索の間で停止する通知

        Returns:
            list[ReferenceCandidate]: 類似度の高い順に並ぶ参照候補
        """

        # 無音に近い参照窓では分母が小さいため、相関と平均との差を倍精度で求める
        centered = query.astype(np.float64)
        centered -= np.mean(centered, axis=0, keepdims=True)
        query_energy = float(np.sum(centered**2))
        if query_energy < 1e-8:
            return []
        candidates: list[ReferenceCandidate] = []
        for index, features in enumerate(self.features):
            if cancel_event is not None and cancel_event.is_set():
                raise CancelledError
            if len(features) < len(query):
                continue
            length = self.fft_lengths[index]
            query_spectrum = np.asarray(fft.rfft(centered, n=length, axis=0))
            correlation = np.asarray(
                fft.irfft(np.sum(self.spectra[index] * np.conj(query_spectrum), axis=1), n=length)
            )[: len(features) - len(query) + 1]
            sums = self.sums[index][len(query) :] - self.sums[index][: -len(query)]
            energy = self.squared_sums[index][len(query) :] - self.squared_sums[index][: -len(query)]
            energy -= np.sum(sums**2, axis=1) / len(query)
            # 変化のない参照窓の相関は0とし、FFT の丸め誤差による偽の候補を除く
            similarity = np.divide(
                correlation,
                np.sqrt(np.maximum(energy * query_energy, 1e-12)),
                out=np.zeros_like(correlation),
                where=energy >= 1e-8,
            )
            # ループする参照は複数箇所を残し、版違いもファイルごとの時刻で検証する
            for _ in range(2):
                position = int(np.argmax(similarity))
                score = float(similarity[position])
                if score < 0.1:
                    break
                candidates.append(ReferenceCandidate(index, position / self.FEATURE_RATE, score))
                first = max(0, position - self.FEATURE_RATE)
                last = min(len(similarity), position + self.FEATURE_RATE + 1)
                similarity[first:last] = -1
        return sorted(candidates, key=lambda candidate: candidate.similarity, reverse=True)[:limit]


class WaveformAlignment:
    """
    相互相関から、小数サンプルのずれと確認できた微小な時間伸縮を求める。
    """

    @staticmethod
    def sample(
        source: AudioSource, start_seconds: float, frames: int, sample_rate: int, rate_ratio: float = 1.0
    ) -> Audio:
        """
        参照の指定時刻から、時間対応に沿って波形を取り出す。

        Args:
            source (AudioSource): 参照音声
            start_seconds (float): 入力の先頭に対応する参照内の時刻
            frames (int): 入力側で必要なサンプル数
            sample_rate (int): 入力側のサンプルレート
            rate_ratio (float): 入力が1秒進む間に参照が進む秒数

        Returns:
            Audio: 時間対応を補正した float32 の参照波形
        """

        # レート変換は soxr に任せ、変換後の小数サンプルだけを位相回転で合わせる
        source_position = start_seconds * source.sample_rate
        source_start = int(np.floor(source_position))
        margin = 512
        source_count = int(np.ceil(frames * source.sample_rate * rate_ratio / sample_rate))
        chunk = source.read(source_start - margin, source_start + source_count + margin)
        if source.sample_rate != sample_rate or abs(rate_ratio - 1) > 1e-10:
            chunk = soxr.resample(chunk, source.sample_rate * rate_ratio, sample_rate, quality='HQ').astype(np.float32)
        position = (source_position - source_start + margin) * sample_rate / (source.sample_rate * rate_ratio)
        first = int(np.floor(position))
        fraction = position - first
        if fraction > 1e-8:
            spectrum = np.asarray(fft.rfft(chunk, axis=0))
            phase = np.exp(2j * np.pi * fft.rfftfreq(len(chunk)) * fraction)
            chunk = np.asarray(fft.irfft(spectrum * phase[:, None], n=len(chunk), axis=0), dtype=np.float32)
        return chunk[first : first + frames]

    @staticmethod
    def correlate(target: Audio, reference: Audio, *, reference_channel: int | None = None) -> tuple[float, float]:
        """
        複数チャンネルの相関を調べ、最も明瞭な波形のずれを返す。

        Args:
            target (Audio): 短い入力波形
            reference (Audio): 検索の余白を含む参照波形
            reference_channel (int | None): 位置の検証に用いる参照チャンネル (省略時は全チャンネルを比較)

        Returns:
            tuple[float, float]: 参照の先頭からの小数サンプル位置と、絶対値の正規化相関
        """

        best_position = 0.0
        best_score = 0.0
        # チャンネルごとに異なる時刻調整を調べる場合は、比較する参照チャンネルを固定する
        reference_channels = range(reference.shape[1]) if reference_channel is None else (reference_channel,)
        for channel in reference_channels:
            reference_wave = reference[:, channel].astype(np.float64)
            prefix = np.pad(np.cumsum(reference_wave**2), (1, 0))
            energy = prefix[len(target) :] - prefix[: -len(target)]
            for target_channel in range(target.shape[1]):
                target_wave = target[:, target_channel].astype(np.float64)
                target_energy = float(np.sum(target_wave**2))
                if target_energy < 1e-12:
                    continue
                correlation = signal.correlate(reference_wave, target_wave, mode='valid', method='fft')
                normalized = np.abs(correlation) / np.sqrt(np.maximum(energy * target_energy, 1e-20))
                position = int(np.argmax(normalized))
                score = float(normalized[position])
                if score <= best_score:
                    continue
                fraction = 0.0
                if 0 < position < len(normalized) - 1:
                    previous, center, following = normalized[position - 1 : position + 2]
                    curvature = previous - 2 * center + following
                    if abs(curvature) > 1e-12:
                        fraction = float(np.clip((previous - following) / (2 * curvature), -0.5, 0.5))
                best_position = position + fraction
                best_score = score
        return best_position, best_score

    @classmethod
    def refine(
        cls,
        target: Audio,
        sample_rate: int,
        source: AudioSource,
        candidate: ReferenceCandidate,
        *,
        reference_channel: int | None = None,
    ) -> Alignment | None:
        """
        候補の前後を波形で検証し、時間のずれが一貫する場合に採用する。

        Args:
            target (Audio): 検索対象の入力窓
            sample_rate (int): 入力のサンプルレート
            source (AudioSource): 候補の参照音声
            candidate (ReferenceCandidate): 帯域特徴で得た参照候補
            reference_channel (int | None): 位置の検証に用いる参照チャンネル (省略時は全チャンネルを比較)

        Returns:
            Alignment | None: 確認できた時間対応 (一致が弱い場合は None)
        """

        analysis_rate = 8000
        duration = len(target) / sample_rate
        analysis = soxr.resample(target, sample_rate, analysis_rate, quality='HQ').astype(np.float32)
        segment_length = min(len(analysis), round(0.8 * analysis_rate))
        if segment_length < analysis_rate // 5:
            return None
        # 5秒窓では重ならない5区間を使い、主声に隠れた区間があっても3点で伸縮を確認できるようにする
        segment_count = 5 if duration >= 4 else 3
        starts = np.unique(np.linspace(0, len(analysis) - segment_length, segment_count).astype(int))
        times: list[float] = []
        offsets: list[float] = []
        scores: list[float] = []
        margin = round(0.4 * analysis_rate)
        for start in starts:
            query = analysis[start : start + segment_length]
            reference = source.read_resampled(
                candidate.start_seconds + start / analysis_rate - margin / analysis_rate,
                segment_length + margin * 2,
                analysis_rate,
            )
            position, score = cls.correlate(query, reference, reference_channel=reference_channel)
            if score >= 0.06:
                times.append((start + segment_length / 2) / analysis_rate)
                offsets.append(candidate.start_seconds + (position - margin) / analysis_rate)
                scores.append(score)
        # 独立した短区間で一致を再確認し、偶然の局所相関を棄却する
        if len(times) < min(2, len(starts)):
            return None
        slope = 0.0
        offset = float(np.median(offsets))
        if len(times) >= 2 and duration >= 1.5:
            # 主声が強い小区間だけが別のピークを拾っても、残りの独立した一致を利用する
            ## 時間伸縮の範囲に収まる組を調べ、同じ時間対応を支持する区間が最も多い組を選ぶ
            time_array = np.asarray(times)
            offset_array = np.asarray(offsets)
            score_array = np.asarray(scores)
            selected = np.zeros(len(times), dtype=np.bool_)
            best_support = (0, 0.0)
            for first, second in combinations(range(len(times)), 2):
                pair_slope = (offsets[second] - offsets[first]) / (times[second] - times[first])
                if abs(pair_slope) > 0.002:
                    continue
                predicted = offsets[first] + pair_slope * (time_array - times[first])
                supported = np.abs(offset_array - predicted) <= 2 / analysis_rate
                support = (int(np.count_nonzero(supported)), float(np.sum(score_array[supported])))
                if support > best_support:
                    selected = supported
                    best_support = support
            if best_support[0] < 2:
                return None
            times = time_array[selected].tolist()
            offsets = offset_array[selected].tolist()
            scores = score_array[selected].tolist()
            # 2点だけなら一定の遅延までを確認し、時間伸縮は3点が同じ増減を支持する場合に限る
            ## 無関係な波形の2つのピークから、任意の伸縮率を作ってしまうことを防ぐ
            if len(times) == 2 and max(offsets) - min(offsets) > 2 / analysis_rate:
                return None
            fitted_slope, intercept = np.polyfit(times, offsets, 1, w=np.asarray(scores))
            deviation = np.max(np.abs(np.asarray(offsets) - (fitted_slope * np.asarray(times) + intercept)))
            if abs(fitted_slope) > 0.002 or deviation > 2 / analysis_rate:
                return None
            # ずれの増加が解析レートの分解能を超えた場合だけ、時間伸縮を補正する
            if len(times) >= 3 and abs(fitted_slope) * (max(times) - min(times)) > 1.5 / analysis_rate:
                slope = float(fitted_slope)
                offset = float(intercept)
        ratio = 1 + slope
        native_length = min(len(target), round(sample_rate * 0.8))
        # 検出済みの時間伸縮を元のレートで詰め、窓の端に残る位相ずれを減らす
        ## 3区間が同じ補正量の増減を支持するときだけ更新し、局所的な誤相関を採用しない
        if slope != 0.0:
            native_times: list[float] = []
            corrections: list[float] = []
            native_scores: list[float] = []
            native_margin = 32
            for native_start in np.linspace(0, len(target) - native_length, 3).astype(int):
                reference = cls.sample(
                    source,
                    offset + (native_start - native_margin) / sample_rate * ratio,
                    native_length + native_margin * 2,
                    sample_rate,
                    ratio,
                )
                position, score = cls.correlate(
                    target[native_start : native_start + native_length], reference, reference_channel=reference_channel
                )
                native_times.append((native_start + native_length / 2) / sample_rate)
                corrections.append((position - native_margin) / sample_rate * ratio)
                native_scores.append(score)
            if min(native_scores) >= 0.06:
                rate_correction, offset_correction = np.polyfit(native_times, corrections, 1, w=native_scores)
                deviation = np.max(
                    np.abs(np.asarray(corrections) - (rate_correction * np.asarray(native_times) + offset_correction))
                )
                if deviation <= 2 / sample_rate and abs(ratio + rate_correction - 1) <= 0.002:
                    ratio += float(rate_correction)
                    offset += float(offset_correction)
        target_start = (len(target) - native_length) // 2
        native_margin = 12
        reference = cls.sample(
            source,
            offset + (target_start - native_margin) / sample_rate * ratio,
            native_length + native_margin * 2,
            sample_rate,
            ratio,
        )
        position, score = cls.correlate(
            target[target_start : target_start + native_length], reference, reference_channel=reference_channel
        )
        if score < 0.06:
            return None
        offset += (position - native_margin) / sample_rate * ratio
        return Alignment(offset, ratio, score)

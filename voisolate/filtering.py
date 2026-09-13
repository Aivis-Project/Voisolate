"""短い多入力フィルタで参照成分を推定し、別区間で減算の妥当性を確かめる。"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from scipy import fft, linalg, signal
from scipy.ndimage import uniform_filter1d

from voisolate.audio import Audio


@dataclass(slots=True)
class ReferenceEstimate:
    """
    検証区間での改善量と、時間変化する音量を反映した参照成分。
    """

    audio: Audio
    improvement: float
    energy_ratio: float
    applied_ranges: list[tuple[int, int]]


class ReferenceFilter:
    """
    入力の各チャンネルを、参照の全チャンネルに掛けた短い FIR で推定する。
    """

    @staticmethod
    def envelope(frames: int, sample_rate: int, ranges: list[tuple[int, int]]) -> Audio:
        """
        対応を確認した範囲の内側で、減算量を滑らかに立ち上げて戻す。

        Args:
            frames (int): 入力窓のサンプル数
            sample_rate (int): 入力のサンプルレート
            ranges (list[tuple[int, int]]): 参照の対応を確認したサンプル範囲

        Returns:
            Audio: 範囲外を0とする、1次元の音量包絡
        """

        envelope = np.zeros(frames, dtype=np.float32)
        for start, stop in ranges:
            envelope[start:stop] = 1
            fade_length = min(round(sample_rate * 0.01), (stop - start) // 2)
            if fade_length > 0:
                fade = np.linspace(0, 1, fade_length, dtype=np.float32)
                if start > 0:
                    envelope[start : start + fade_length] *= fade
                if stop < frames:
                    envelope[stop - fade_length : stop] *= fade[::-1]
        return envelope

    @staticmethod
    def has_consistent_spectrum(
        target: Audio, prediction: Audio, sample_rate: int, block_length: int, tolerance: float = 0.005
    ) -> bool:
        """
        参照にだけ含まれる強い成分がなく、窓全体を減算できるか確認する。

        Args:
            target (Audio): 入力窓の波形
            prediction (Audio): 短い FIR と音量で推定した参照成分
            sample_rate (int): 波形のサンプルレート
            block_length (int): FIR の推定に使う交互の小区間の長さ
            tolerance (float): 対応が見つからない参照成分の許容割合 (参照全体のエネルギー比)

        Returns:
            bool: 参照全体の減算を支持できる場合は True
        """

        # 参照が弱い場面では主声との偶然相関が支配的になるため、この周波数比較は使わない
        prediction_energy = float(np.sum(prediction.astype(np.float64) ** 2))
        target_energy = float(np.sum(target.astype(np.float64) ** 2))
        if prediction_energy < target_energy * 0.15:
            return True
        hop_length = 512
        transform = signal.ShortTimeFFT.from_window('hann', sample_rate, 2048, 2048 - hop_length, scale_to='magnitude')
        target_spectrum = transform.stft(target.T)
        prediction_spectrum = transform.stft(prediction.T)
        times = transform.t(len(target))
        training_frames = (np.floor(np.maximum(times, 0) * sample_rate / block_length).astype(int) % 2) == 0
        # 係数推定と同じ小区間だけを使い、残す主声の瞬間的な位相へ判定を追随させない
        ## 隣り合う3周波数と5秒を平均し、短い偶然相関と持続する参照成分の不足を区別する
        frame_span = round(sample_rate * 5 / hop_length) | 1
        cross = np.real(target_spectrum * np.conj(prediction_spectrum)) * training_frames
        power = np.abs(prediction_spectrum) ** 2 * training_frames
        cross = uniform_filter1d(cross, size=3, axis=1, mode='constant')
        power = uniform_filter1d(power, size=3, axis=1, mode='constant')
        cross = uniform_filter1d(cross, size=frame_span, axis=2, mode='constant')
        power = uniform_filter1d(power, size=frame_span, axis=2, mode='constant')
        unsupported_energy = float(np.sum(power[cross < power * 0.75]))
        # 参照成分のうち許容割合 (既定 0.5%) 以上に対応が見つからない場合は、別歌唱などの部分一致として窓を保持する
        return unsupported_energy <= float(np.sum(power)) * tolerance

    @staticmethod
    def estimate(
        target: Audio,
        reference: Audio,
        sample_rate: int,
        taps: int = 64,
        continuous: bool = False,
    ) -> ReferenceEstimate | None:
        """
        フィルタと音量を推定し、未使用の小区間で効果が確認できた場合に返す。

        Args:
            target (Audio): 入力窓の波形
            reference (Audio): 時間対応済みの参照 (入力より taps−1 サンプル長い前後余白を持つ)
            sample_rate (int): 両波形のサンプルレート
            taps (int): 参照チャンネルごとのフィルタ長
            continuous (bool): 隣接窓で確認済みの参照が続いている窓として、区間ごとの採用判定と音量の変化を緩やかにするか

        Returns:
            ReferenceEstimate | None: 減算する参照成分と検証結果 (効果が確認できない場合は None)
        """

        if len(reference) != len(target) + taps - 1:
            raise ValueError('Aligned reference must include the FIR context samples.')
        center = taps // 2
        left_context = taps - 1 - center
        aligned = reference[left_context : left_context + len(target)]
        block_length = max(taps * 4, round(sample_rate * 0.5))
        training_mask = (np.arange(len(target)) // block_length) % 2 == 0
        validation_mask = ~training_mask
        if np.count_nonzero(validation_mask) < taps * 4:
            return None

        # 交互の0.5秒区間で推定し、残りの区間を候補の比較へ残す
        ## 短い FIR の正規方程式を相関から作るため、サンプル数×タップ数の行列を保持する必要がない
        training_reference = aligned.astype(np.float64) * training_mask[:, None]
        training_target = target.astype(np.float64) * training_mask[:, None]
        transform_length = cast(int, fft.next_fast_len(len(target) * 2))
        reference_spectrum = np.asarray(fft.rfft(training_reference, n=transform_length, axis=0))
        target_spectrum = np.asarray(fft.rfft(training_target, n=transform_length, axis=0))
        dimension = reference.shape[1] * taps
        covariance = np.empty((dimension, dimension), dtype=np.float64)
        cross = np.empty((dimension, target.shape[1]), dtype=np.float64)
        differences = np.arange(taps)[:, None] - np.arange(taps)[None, :]
        for first_channel in range(reference.shape[1]):
            first_slice = slice(first_channel * taps, (first_channel + 1) * taps)
            for second_channel in range(reference.shape[1]):
                second_slice = slice(second_channel * taps, (second_channel + 1) * taps)
                correlation = np.asarray(
                    fft.irfft(
                        np.conj(reference_spectrum[:, first_channel]) * reference_spectrum[:, second_channel],
                        n=transform_length,
                    )
                )
                covariance[first_slice, second_slice] = correlation[differences % transform_length]
            for channel in range(target.shape[1]):
                correlation = np.asarray(
                    fft.irfft(
                        np.conj(reference_spectrum[:, first_channel]) * target_spectrum[:, channel],
                        n=transform_length,
                    )
                )
                cross[first_slice, channel] = correlation[(np.arange(taps) - center) % transform_length]

        # ほぼ同じ左右チャンネルでも解けるよう、信号強度に応じた小さな正則化を加える
        regularization = max(float(np.trace(covariance)) / dimension * 1e-3, 1e-12)
        covariance.flat[:: dimension + 1] += regularization
        filters = linalg.solve(covariance, cross, assume_a='pos').reshape(reference.shape[1], taps, target.shape[1])
        prediction = np.zeros_like(target)
        for reference_channel in range(reference.shape[1]):
            for target_channel in range(target.shape[1]):
                prediction[:, target_channel] += signal.fftconvolve(
                    reference[:, reference_channel],
                    filters[reference_channel, :, target_channel],
                    mode='valid',
                ).astype(np.float32)

        # 推定に使った区間から音量の制御点を作り、未使用区間の音量はその間を補間する
        gain_positions: list[float] = []
        gains: list[float] = []
        for start in range(0, len(target), block_length * 2):
            stop = min(len(target), start + block_length)
            predicted_chunk = prediction[start:stop].astype(np.float64)
            energy = float(np.sum(predicted_chunk**2))
            if energy < 1e-12:
                continue
            gain = float(np.sum(predicted_chunk * target[start:stop]) / energy)
            gain_positions.append((start + stop - 1) / 2)
            gains.append(float(np.clip(gain, 0, 3)))
        if len(gains) == 0:
            return None
        # 連続した参照では音量が数秒で大きく上下することはないので、発話に引っ張られた制御点は窓の中央値の半分〜2倍に収める
        if continuous is True:
            median_gain = float(np.median(gains))
            gains = [float(np.clip(gain, median_gain * 0.5, median_gain * 2)) for gain in gains]
        gain_envelope = np.interp(np.arange(len(target)), gain_positions, gains)
        prediction *= gain_envelope[:, None].astype(np.float32)
        validation_target = target[validation_mask].astype(np.float64)
        validation_prediction = prediction[validation_mask].astype(np.float64)
        validation_energy = float(np.sum(validation_target**2))
        if validation_energy < 1e-12:
            return None
        validation_cross = float(np.sum(validation_target * validation_prediction))
        validation_prediction_energy = float(np.sum(validation_prediction**2))
        improvement = float((2 * validation_cross - validation_prediction_energy) / validation_energy)
        if continuous is True:
            # 連続した参照では、発話が大きい窓でも減算を続ける
            ## 入力全体に対する改善率は発話の大きさで決まってしまうので、推定した参照成分が未使用区間にも同じ大きさで存在するか
            ## (参照成分に対する最小二乗ゲインが 0.5〜2 倍に収まるか) で、参照が本当に流れているかを判定する
            if validation_prediction_energy < 1e-12:
                return None
            validation_gain = validation_cross / validation_prediction_energy
            if validation_gain < 0.5 or validation_gain > 2.0:
                return None
        elif improvement < 0.002:
            return None

        # 局所的に一致が消えた区間は入力を保持し、曲の切り替わりや参照外の音を保つ
        ## 連続した参照では発話による瞬間的な相関低下を採用停止へ結び付けず、減算で区間のエネルギーが減るかだけを0.5秒単位で確かめる
        ## 1区間だけ孤立して落ちた判定は発話の偶然相関とみなして採用側へ戻し、曲の切り替わりのように続けて落ちる区間だけを外す
        confirmation_length = (
            max(taps * 4, round(sample_rate * 0.5)) if continuous is True else max(taps * 4, round(sample_rate * 0.25))
        )
        block_count = int(np.ceil(len(target) / confirmation_length))
        accepted_blocks = np.zeros(block_count, dtype=np.bool_)
        for block in range(block_count):
            start = block * confirmation_length
            stop = min(len(target), start + confirmation_length)
            predicted_chunk = prediction[start:stop].astype(np.float64)
            target_chunk = target[start:stop].astype(np.float64)
            predicted_energy = float(np.sum(predicted_chunk**2))
            target_energy = float(np.sum(target_chunk**2))
            cross_energy = float(np.sum(predicted_chunk * target_chunk))
            correlation = cross_energy / max(np.sqrt(predicted_energy * target_energy), 1e-12)
            has_energy_reduction = 2 * cross_energy > predicted_energy
            accepted_blocks[block] = has_energy_reduction and (continuous is True or correlation >= 0.06)
        if continuous is True:
            for block in range(1, block_count - 1):
                if accepted_blocks[block - 1] and accepted_blocks[block + 1]:
                    accepted_blocks[block] = True
        accepted = np.repeat(accepted_blocks, confirmation_length)[: len(target)]
        # クロスフェードは一致が確認できた区間の内側に置く
        edges = np.diff(np.pad(accepted.astype(np.int8), (1, 1)))
        ranges = list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist()))
        prediction *= ReferenceFilter.envelope(len(target), sample_rate, ranges)[:, None]
        # 曲の切り替わりで対応しなくなった範囲を除いてから、参照に余分な成分がないか調べる
        ## 連続した参照の途中でも、参照にだけ歌声がある別歌唱を引き続けないよう検査は残し、
        ## 発話が強い窓で同じ録音の参照を見送らないよう許容割合だけを緩める
        tolerance = 0.02 if continuous is True else 0.005
        if ReferenceFilter.has_consistent_spectrum(target, prediction, sample_rate, block_length, tolerance) is False:
            return None
        input_energy = float(np.sum(target.astype(np.float64) ** 2))
        if len(ranges) == 0 or input_energy < 1e-12:
            return None
        energy_ratio = float(np.sum(prediction.astype(np.float64) ** 2) / input_energy)
        return ReferenceEstimate(prediction, improvement, energy_ratio, ranges)

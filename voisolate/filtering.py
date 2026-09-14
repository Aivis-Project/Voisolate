"""参照の対応を検証し、音色と音量を合わせた減算成分を推定する。"""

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
    短い FIR で参照の対応を確認し、音色と音量を補正した減算成分を推定する。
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
        # 係数推定に使った小区間を中心とするフレームから、持続する参照成分を判定する
        ## 隣り合う3周波数と5秒を平均し、短い偶然相関と持続する参照成分の不足を区別する
        frame_span = round(sample_rate * 5 / hop_length) | 1
        cross = np.real(target_spectrum * np.conj(prediction_spectrum)) * training_frames
        power = np.abs(prediction_spectrum) ** 2 * training_frames
        cross = uniform_filter1d(cross, size=3, axis=1, mode='constant')
        power = uniform_filter1d(power, size=3, axis=1, mode='constant')
        cross = uniform_filter1d(cross, size=frame_span, axis=2, mode='constant')
        power = uniform_filter1d(power, size=frame_span, axis=2, mode='constant')
        # 入力との相関が不足した帯域のエネルギーを集計し、参照にだけある声の混入を検出する
        unsupported_energy = float(np.sum(power[cross < power * 0.75]))
        # 対応しない帯域が許容割合 (既定 0.5%) を超える場合は、別歌唱などの部分一致として窓を保持する
        return unsupported_energy <= float(np.sum(power)) * tolerance

    @staticmethod
    def fit_reference(
        target: Audio,
        reference: Audio,
        taps: int,
        block_length: int,
        gain_envelope: Audio,
    ) -> Audio:
        """
        既知の音量変化を含めて短い FIR を推定し、音色を合わせた参照を返す。

        Args:
            target (Audio): 入力窓の波形
            reference (Audio): 時間対応済みの参照 (入力より taps−1 サンプル長い前後余白を持つ)
            taps (int): 参照チャンネルごとのフィルタ長
            block_length (int): 推定と検証に交互に使う小区間のサンプル数
            gain_envelope (Audio): 前の推定で得た音量の変化 (初回はすべて1)

        Returns:
            Audio: 短い FIR を適用した参照 (音量包絡は含めない)
        """

        center = taps // 2
        left_context = taps - 1 - center
        aligned = reference[left_context : left_context + len(target)]
        training_mask = (np.arange(len(target)) // block_length) % 2 == 0

        # 交互の小区間で推定し、残りの区間を候補の比較へ残す
        ## 短い FIR の正規方程式を相関から作るため、サンプル数×タップ数の行列を保持する必要がない
        ## 音量包絡を説明変数側へ掛け、フェードと周波数ごとの音色の違いを分けて推定する
        training_reference = aligned.astype(np.float64) * (training_mask * gain_envelope)[:, None]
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
        return prediction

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
            continuous (bool): 隣接窓で確認済みの参照が続いている窓として、区間ごとの採用判定を緩めるか

        Returns:
            ReferenceEstimate | None: 減算する参照成分と検証結果 (効果が確認できない場合は None)
        """

        if len(reference) != len(target) + taps - 1:
            raise ValueError('Aligned reference must include the FIR context samples.')
        block_length = max(taps * 4, round(sample_rate * 0.1))
        training_mask = (np.arange(len(target)) // block_length) % 2 == 0
        validation_mask = ~training_mask
        if np.count_nonzero(validation_mask) < taps * 4:
            return None

        # 音量を先に一定と仮定して音色を求め、推定した音量変化を使って音色を2回補正する
        ## 各反復でも同じ推定区間を使い、検証区間は減算の妥当性を確かめるために残す
        gain_envelope = np.ones(len(target), dtype=np.float32)
        prediction = np.zeros_like(target)
        for _ in range(3):
            prediction = ReferenceFilter.fit_reference(target, reference, taps, block_length, gain_envelope)
            # 前後の推定区間の相関をまとめ、重なった声による一瞬の揺れを音量変化と誤認しないようにする
            ## 制御点は0.2秒ごとに置き、前後を含む0.5秒のうち係数推定に使ったサンプルだけを集計する
            gain_positions: list[float] = []
            gains: list[float] = []
            mean_energy = float(np.mean(np.sum(prediction.astype(np.float64) ** 2, axis=1)))
            for center in range(0, len(target), block_length * 2):
                start = max(0, center - block_length * 2)
                stop = min(len(target), center + block_length * 3)
                predicted_chunk = prediction[start:stop].astype(np.float64)
                chunk_mask = training_mask[start:stop]
                sample_energy = np.sum(predicted_chunk**2, axis=1) * chunk_mask
                energy = float(np.sum(sample_energy))
                # 休符ににじんだ FIR の端だけでは音量を推定せず、前後の有音区間から補間する
                if energy < max(mean_energy * np.count_nonzero(chunk_mask) * 0.01, 1e-12):
                    continue
                gain = float(np.sum(predicted_chunk * target[start:stop] * chunk_mask[:, None]) / energy)
                # 音が偏った小区間でもフェードの時刻をずらさないよう、参照のエネルギーで制御点の位置を重み付けする
                position = float(np.sum(np.arange(start, stop) * sample_energy) / energy)
                # 無音が続き同じ有音区間だけを集計した場合は、前の制御点を残して次の有音区間へ進む
                if len(gain_positions) > 0 and position <= gain_positions[-1]:
                    continue
                gain_positions.append(position)
                gains.append(float(np.clip(gain, 0, 3)))
            if len(gains) == 0:
                return None
            # 窓の端で音量を固定するとフェードが追従しきれないため、隣り合う制御点の傾きを端まで延長する
            ## フェードアウトは0まで追従し、参照の音量に合わせて減算量も下げる
            if len(gains) > 1:
                first_slope = (gains[1] - gains[0]) / (gain_positions[1] - gain_positions[0])
                last_slope = (gains[-1] - gains[-2]) / (gain_positions[-1] - gain_positions[-2])
                first_gain = float(np.clip(gains[0] - gain_positions[0] * first_slope, 0, 3))
                last_gain = float(np.clip(gains[-1] + (len(target) - 1 - gain_positions[-1]) * last_slope, 0, 3))
                gain_positions = [0, *gain_positions, len(target) - 1]
                gains = [first_gain, *gains, last_gain]
            gain_envelope = np.interp(np.arange(len(target)), gain_positions, gains).astype(np.float32)
        prediction *= gain_envelope[:, None]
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

    @staticmethod
    def has_overlapping_positions(target: Audio, reference: Audio, channels: int, sample_rate: int) -> bool:
        """
        確認済みの複数の参照位置が、同じ時刻に混ざっているかを別サンプルで検証する。

        Args:
            target (Audio): 入力窓の波形
            reference (Audio): 参照位置ごとの波形をチャンネル方向へ並べた配列
            channels (int): 参照位置1つのチャンネル数
            sample_rate (int): 両波形のサンプルレート

        Returns:
            bool: 短区間の過半数で、複数位置の併用が単独の参照より明瞭に一致するか
        """

        improvements: list[float] = []
        block_length = max(1, round(sample_rate * 0.25))
        for first in range(0, len(target), block_length):
            stop = min(len(target), first + block_length)
            original = target[first:stop].astype(np.float64)
            aligned = reference[first:stop].astype(np.float64)
            # 係数を5msごとの交互の区間で求め、残りのサンプルで単独と併用の予測を比較する
            training = (np.arange(len(original)) // max(1, round(sample_rate * 0.005))) % 2 == 0
            # 比較用のサンプルを取れない末尾と、無音の区間は判定対象から外す
            if np.count_nonzero(~training) == 0 or np.count_nonzero(original) == 0:
                continue
            errors: list[float] = []
            # 各位置だけで説明できる残差と全位置で説明できる残差を、同じチャンネル変換で測る
            for matrix in [
                *(aligned[:, index : index + channels] for index in range(0, aligned.shape[1], channels)),
                aligned,
            ]:
                covariance = matrix[training].T @ matrix[training]
                ridge = max(float(np.trace(covariance)) * 1e-5, 1e-12)
                mapping = np.linalg.solve(
                    covariance + np.eye(matrix.shape[1]) * ridge, matrix[training].T @ original[training]
                )
                residual = original[~training] - matrix[~training] @ mapping
                errors.append(float(np.sum(residual**2)))
            improvements.append(1 - errors[-1] / max(min(errors[:-1]), 1e-20))
        # 参照位置の確定と同じ0.2の二乗を改善率の基準にし、単独では残るエネルギーの4%以上の減少を求める
        ## 孤立した時刻変更の境界だけでも一時的に改善するため、短区間の過半数で一致する場合に併用する
        return (
            len(improvements) > 0 and int(np.count_nonzero(np.asarray(improvements) > 0.2**2)) > len(improvements) / 2
        )

    @staticmethod
    def refine(target: Audio, prediction: Audio, sample_rate: int, *, has_overlapping_positions: bool = False) -> Audio:
        """
        対応を確認済みの参照成分について、音色の違いと短い音量変化を補正する。

        参照の時間対応と適用範囲が確定した後に使います。
        音色は窓全体から推定し、全帯域に共通の音量だけを短い間隔で更新します。

        Args:
            target (Audio): 入力窓の波形
            prediction (Audio): 対応を確認した参照波形 (参照位置ごとのチャンネルを連結可能)
            sample_rate (int): 両波形のサンプルレート
            has_overlapping_positions (bool): 複数の参照位置のチャンネルを同時に使うか

        Returns:
            Audio: 音色と音量を補正した減算成分 (対応範囲の外は0)
        """

        # 約43msの波形を約11msずつ進め、参照の音色と音量を同じ周波数表現で推定する
        ## SciPy の短時間フーリエ変換に分割と再構成を任せ、ここでは参照との差を推定する係数を求める
        window_length = round(sample_rate * 2048 / 48000)
        hop_length = round(sample_rate * 512 / 48000)
        transform = signal.ShortTimeFFT.from_window(
            'hann', sample_rate, window_length, window_length - hop_length, scale_to='magnitude'
        )
        reference = prediction.astype(np.float64)
        reference_spectrum = transform.stft(reference.T).transpose(1, 2, 0)
        target_spectrum = transform.stft(target.T).transpose(1, 2, 0)
        channels = reference.shape[1]
        # 最初に全帯域で共通するチャンネル関係を求め、極性や大まかな音量差を合わせる
        ## 音量を一定としたまま音色を推定し始めると、フェードによる差まで音色に取り込んでしまう
        covariance = reference.T @ reference
        regularization = max(float(np.trace(covariance)) * 1e-5, 1e-12)
        mapping = np.linalg.solve(covariance + np.eye(channels) * regularization, reference.T @ target)
        filters = np.tile(mapping, (reference_spectrum.shape[0], 1, 1)).astype(np.complex128)
        # 参照位置を増やした場合は音色の自由度を絞り、各帯域で偶然一致する別の声を残す
        ## 遅延は整列済みなので、音色の補正は中心の前後128サンプル相当 (48kHz) へ滑らかに絞る
        filter_window = None
        if has_overlapping_positions is True:
            support = max(3, round(sample_rate * 256 / 48000))
            positions = np.arange(window_length)
            distance = np.minimum(positions, window_length - positions)
            filter_window = np.where(distance < support / 2, 0.5 + 0.5 * np.cos(2 * np.pi * distance / support), 0)
        envelope = np.ones(len(target), dtype=np.float64)
        corrected = reference
        for iteration in range(5):
            # 初回に音量変化を求めてから、音色と音量を交互に4回更新する
            if iteration > 0:
                # 音量変化を先に参照へ掛け、窓全体で共通する音色の違いを全チャンネルから推定する
                ## 残差の大きい時刻・帯域の重みを下げ、重なった別の声より参照との対応を強く使う
                gain_reference = transform.stft((reference * envelope[:, None]).T).transpose(1, 2, 0)
                for _ in range(3):
                    estimated = np.einsum('ftc,fco->fto', gain_reference, filters)
                    error = np.sum(np.abs(target_spectrum - estimated) ** 2, axis=-1)
                    error_floor = np.maximum(np.median(error, axis=1, keepdims=True) * 0.01, 1e-14)
                    weights = 1 / np.sqrt(np.maximum(error, error_floor))
                    covariance = np.einsum('ftc,ftd,ft->fcd', np.conj(gain_reference), gain_reference, weights)
                    cross = np.einsum('ftc,fto,ft->fco', np.conj(gain_reference), target_spectrum, weights)
                    # 同じ波形の左右チャンネルや無音の帯域でも、信号強度に応じた正則化で係数を確定する
                    regularization = np.maximum(np.trace(covariance, axis1=-2, axis2=-1).real * 1e-5, 1e-12)
                    filters = np.linalg.solve(covariance + regularization[:, None, None] * np.eye(channels), cross)
                    # インパルス応答の中心に窓を掛け、周波数ごとの推定を短い音色補正へ戻す
                    if filter_window is not None:
                        response = np.fft.irfft(filters, n=window_length, axis=0)
                        filters = np.fft.rfft(response * filter_window[:, None, None], n=window_length, axis=0)
            # 推定した音色を参照へ適用し、音量の変化は再構成した波形への倍率として扱う
            estimated = np.einsum('ftc,fco->fto', reference_spectrum, filters)
            corrected = transform.istft(estimated.transpose(2, 0, 1), k1=len(target)).T
            corrected_spectrum = transform.stft(corrected.T)
            target_channels = target_spectrum.transpose(2, 0, 1)
            power = np.abs(corrected_spectrum) ** 2
            cross = np.real(target_channels * np.conj(corrected_spectrum))
            gains = np.interp(transform.t(len(target)) * sample_rate, np.arange(len(target)), envelope)
            for _ in range(5):
                # 全帯域と全チャンネルをまとめ、音量の推定が特定の声の倍音だけへ追従するのを抑える
                ## 残差がほぼ0の帯域の重みは、その帯域の時間中央値を基準に上限を置く
                error = np.abs(target_channels - corrected_spectrum * gains) ** 2
                error_floor = np.maximum(np.median(error, axis=2, keepdims=True) * 0.01, 1e-14)
                weights = 1 / np.sqrt(np.maximum(error, error_floor))
                numerator = uniform_filter1d(np.sum(cross * weights, axis=(0, 1)), size=3)
                denominator = uniform_filter1d(np.sum(power * weights, axis=(0, 1)), size=3)
                # 実際の音量は音色係数との積で決まるため、倍率の上限を固定せず非負の推定値を使う
                gains = np.maximum(numerator / np.maximum(denominator, 1e-12), 0)
            envelope = np.interp(np.arange(len(target)) / sample_rate, transform.t(len(target)), gains)
        # 音色補正で範囲の外へにじんだ成分を除き、対応を確認した場所だけを減算対象に保つ
        corrected *= envelope[:, None]
        corrected[np.all(prediction == 0, axis=1)] = 0
        return corrected.astype(np.float32)

    @staticmethod
    def overlap_weights(target: Audio, prediction: Audio, sample_rate: int) -> Audio:
        """
        同じ位置へ重なる予測について、残留が小さい窓を重くする係数を返す。

        Args:
            target (Audio): 入力の波形
            prediction (Audio): 音色と音量を補正し、対応範囲へフェードした参照成分
            sample_rate (int): 波形のサンプルレート

        Returns:
            Audio: 0.5秒ごとの残留に基づき、境界を10msで滑らかにした重みの倍率
        """

        # 同じ参照を検出した窓でも、場面が混ざると片方だけ予測が弱くなるため、局所的な残留で比率を決める
        factors = np.empty(len(target), dtype=np.float32)
        block_length = round(sample_rate * 0.5)
        for start in range(0, len(target), block_length):
            stop = min(start + block_length, len(target))
            original = target[start:stop].astype(np.float64)
            residual = original - prediction[start:stop]
            input_energy = float(np.sum(original**2))
            residual_energy = float(np.sum(residual**2))
            # 残留のエネルギー比が1%以下の窓は同じ重み100とし、微小な誤差の差より既存のクロスフェードを優先する
            factors[start:stop] = input_energy / max(residual_energy, input_energy * 0.01, 1e-12)
        # 比較区間の境界では倍率だけを滑らかに変え、予測波形の位相と対応範囲を保つ
        uniform_filter1d(factors, size=max(1, round(sample_rate * 0.01)), mode='nearest', output=factors)
        return factors

    @staticmethod
    def select_segments(
        target: Audio, estimates: list[ReferenceEstimate], sample_rate: int, taps: int
    ) -> tuple[Audio, list[list[tuple[int, int]]]]:
        """
        検証済みの参照候補を短い区間ごとに比較し、場面の切り替わりに合わせて接続する。

        Args:
            target (Audio): 入力窓の波形
            estimates (list[ReferenceEstimate]): 同じ入力窓で対応を検証した参照候補
            sample_rate (int): 波形のサンプルレート
            taps (int): 候補の検証に使った FIR の長さ

        Returns:
            tuple[Audio, list[list[tuple[int, int]]]]: 接続した予測波形と、入力した候補の順序に対応する採用サンプル範囲
        """

        # 係数の推定に使わなかったサンプルで比較し、場面が切り替わる前の弱い参照も正しく選ぶ
        ## 区間の長さは連続した参照の検証とそろえ、各時刻で残差が最も小さくなる候補を選ぶ
        block_length = max(taps * 4, round(sample_rate * 0.5))
        validation_mask = (np.arange(len(target)) // max(taps * 4, round(sample_rate * 0.1))) % 2 == 1
        selected = np.empty(len(target), dtype=np.int32)
        for start in range(0, len(target), block_length):
            stop = min(len(target), start + block_length)
            original = target[start:stop].astype(np.float64)
            errors = [
                np.sum((original - estimate.audio[start:stop])[validation_mask[start:stop]] ** 2)
                for estimate in estimates
            ]
            selected[start:stop] = int(np.argmin(errors))

        # 選ぶ参照が変わる境界は10msで混ぜ、各候補が検証済みの範囲にだけ重みを持たせる
        prediction = np.zeros_like(target)
        total_weight = np.zeros(len(target), dtype=np.float32)
        selected_ranges: list[list[tuple[int, int]]] = []
        for index, estimate in enumerate(estimates):
            weight = uniform_filter1d(
                (selected == index).astype(np.float32), size=max(1, round(sample_rate * 0.01)), mode='nearest'
            )
            weight *= ReferenceFilter.envelope(len(target), sample_rate, estimate.applied_ranges) > 0
            prediction += estimate.audio * weight[:, None]
            total_weight += weight
            edges = np.diff(np.pad((weight > 0).astype(np.int8), (1, 1)))
            selected_ranges.append(list(zip(np.flatnonzero(edges == 1).tolist(), np.flatnonzero(edges == -1).tolist())))
        # 対応がある候補だけで平均し、候補がないサンプルの減算量は0に保つ
        prediction /= np.maximum(total_weight[:, None], np.float32(1e-12))
        return prediction, selected_ranges

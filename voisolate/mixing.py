"""参照のチャンネルの混ざり方と、位置ごとの音量変化を推定する。"""

from concurrent.futures import ThreadPoolExecutor
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import signal
from scipy.ndimage import uniform_filter1d
from scipy.optimize import OptimizeResult, minimize_scalar

from voisolate.audio import Audio
from voisolate.spectral import SpectralTransform


class ReferenceMixing:
    """
    参照チャンネルから各出力への音色と、参照位置ごとの音量変化を推定する。
    """

    @staticmethod
    def fit(
        target: Audio,
        references: list[Audio],
        sample_rate: int,
        *,
        is_aggressive: bool = False,
        _max_workers: int | None = None,
    ) -> Audio:
        """
        周波数成分ごとに、各参照の音色と時間変化する音量を推定する。

        Args:
            target (Audio): サンプルとチャンネルの2次元配列で表した入力波形
            references (list[Audio]): 入力と同じ長さへ整列した参照群 (チャンネル数は参照ごとに異なってよい)
            sample_rate (int): 全波形に共通するサンプルレート
            is_aggressive (bool): 短い音量変化と広い音色差への追従を優先するか
            _max_workers (int | None): Canceller が処理全体の並列度に合わせるための周波数成分の上限

        Returns:
            Audio: 全参照から推定した減算成分 (全参照が0のサンプルは0)
        """

        if len(references) == 0 or any(len(reference) != len(target) for reference in references):
            raise ValueError('At least one aligned reference with the same length as the target is required.')
        if _max_workers is not None and _max_workers < 1:
            raise ValueError('At least one worker is required.')
        # 入力と参照を同じ相補成分に分け、低音と高音で異なる混合比を別々に推定する
        ## 各成分の和を元波形へ一致させ、分割前の音量と位相を保つ
        target_bands = ReferenceMixing._split_bands(target, sample_rate)
        reference_bands = [ReferenceMixing._split_bands(reference, sample_rate) for reference in references]

        def fit_band(index: int) -> Audio:
            """
            同じ周波数成分に属する全参照をまとめて推定する。

            Args:
                index (int): 低い周波数から並べた成分の位置

            Returns:
                Audio: 指定した周波数成分の減算波形
            """

            return ReferenceMixing._fit_band(
                target_bands[index], [bands[index] for bands in reference_bands], sample_rate, is_aggressive
            )

        # 成分間に依存がない計算だけを並行し、加算の順番は常に周波数順へ固定する
        result = np.zeros_like(target)
        # 窓を並列に処理しているときは、そのスレッドを使って帯域を順に計算する
        if _max_workers == 1:
            for index in range(len(target_bands)):
                result += fit_band(index)
        else:
            with ThreadPoolExecutor(max_workers=min(len(target_bands), _max_workers or len(target_bands))) as executor:
                for prediction in executor.map(fit_band, range(len(target_bands))):
                    result += prediction
        # 参照の適用範囲の外に伸びたフィルターの裾を0へ戻す
        has_reference = np.any(np.concatenate(references, axis=1) != 0, axis=1)
        result[~has_reference] = 0
        return result

    @staticmethod
    def _split_bands(audio: Audio, sample_rate: int) -> list[Audio]:
        """
        和が元波形になる、約1オクターブ幅の周波数成分へ分割する。

        Args:
            audio (Audio): 分割する波形
            sample_rate (int): 波形のサンプルレート

        Returns:
            list[Audio]: 低い周波数から並べた相補成分
        """

        previous = np.zeros_like(audio, dtype=np.float64)
        bands: list[Audio] = []
        # 低域通過フィルターの差を使い、最後の成分へ残りの全周波数を含める
        for cutoff in (125, 250, 500, 1000, 2000, 4000, 8000):
            if cutoff >= sample_rate / 2:
                break
            coefficients = signal.butter(4, cutoff, btype='lowpass', fs=sample_rate, output='sos')
            current = signal.sosfiltfilt(coefficients, audio, axis=0)
            bands.append((current - previous).astype(np.float32))
            previous = current
        bands.append((audio - previous).astype(np.float32))
        return bands

    @staticmethod
    def _fit_band(target: Audio, references: list[Audio], sample_rate: int, is_aggressive: bool) -> Audio:
        """
        1つの周波数成分内で、全参照から各出力への音色と音量を求める。

        Args:
            target (Audio): 入力の周波数成分
            references (list[Audio]): 入力と同じ方法で分割した参照群
            sample_rate (int): 全波形に共通するサンプルレート
            is_aggressive (bool): 音色の時間幅を制限せず、短い間隔で音量を推定するか

        Returns:
            Audio: この周波数成分から推定した減算波形
        """

        # 時間・周波数への分割と再構成は、通常の音色補正と同じ変換を使う
        window_length = round(sample_rate * 2048 / 48000)
        hop_length = round(sample_rate * 512 / 48000)
        transform = SpectralTransform(sample_rate, window_length, hop_length)
        reference_groups = [reference.astype(np.float64) for reference in references]
        reference = np.concatenate(reference_groups, axis=1)
        channel_boundaries = np.cumsum([0, *[group.shape[1] for group in reference_groups]])
        spectra = [transform.stft(group.T).transpose(1, 2, 0) for group in reference_groups]
        target_spectrum = transform.stft(target.T).transpose(1, 2, 0)
        channels = reference.shape[1]
        # 初回は全帯域で共通するチャンネル関係を求め、音量の変化を先に推定する
        covariance = reference.T @ reference
        regularization = max(float(np.trace(covariance)) * 1e-5, 1e-12)
        mapping = np.linalg.solve(covariance + np.eye(channels) * regularization, reference.T @ target)
        filters = np.tile(mapping, (target_spectrum.shape[0], 1, 1)).astype(np.complex128)
        # 遅延は整列済みなので、通常モードの音色補正を中心の前後128サンプル相当 (48kHz) へ絞る
        ## 各帯域の係数が偶然一致する別の声へ追従するのを抑え、参照側の短い音色差を表す
        support = max(3, round(sample_rate * 256 / 48000))
        positions = np.arange(window_length)
        distance = np.minimum(positions, window_length - positions)
        taper = np.where(distance < support / 2, 0.5 + 0.5 * np.cos(2 * np.pi * distance / support), 0)
        envelopes = np.ones((len(target), len(reference_groups)))
        corrected: list[NDArray[np.float64]] = []
        for iteration in range(5):
            if iteration > 0:
                # 同時に鳴る参照をまとめて解き、片方の残留をもう片方の音色へ取り込むのを抑える
                gain_reference = transform.stft(
                    np.concatenate(
                        [group * envelopes[:, index, None] for index, group in enumerate(reference_groups)], axis=1
                    ).T
                ).transpose(1, 2, 0)
                # 音色係数を更新する間は参照スペクトルが共通なので、複素共役の転置を一度だけ求める
                reference_transposed = np.conj(gain_reference).transpose(0, 2, 1)
                for _ in range(3):
                    estimated = gain_reference @ filters
                    error = np.sum(np.abs(target_spectrum - estimated) ** 2, axis=-1)
                    error_floor = np.maximum(np.median(error, axis=1, keepdims=True) * 0.01, 1e-14)
                    weights = 1 / np.sqrt(np.maximum(error, error_floor))
                    # 周波数ごとの行列積にまとめ、多チャンネル参照の積和を効率よく計算する
                    covariance = reference_transposed @ (gain_reference * weights[:, :, None])
                    cross = reference_transposed @ (target_spectrum * weights[:, :, None])
                    regularization = np.maximum(np.trace(covariance, axis1=-2, axis2=-1).real * 1e-5, 1e-12)
                    filters = np.linalg.solve(covariance + regularization[:, None, None] * np.eye(channels), cross)
                    # 通常モードは更新のたびに短いインパルス応答へ戻し、その係数で次の残差を評価する
                    if is_aggressive is False:
                        response = np.fft.irfft(filters, n=window_length, axis=0)
                        filters = np.fft.rfft(response * taper[:, None, None], n=window_length, axis=0)
                    del estimated, error, weights
                # 音色の推定に使ったスペクトルはここまでなので、音量の推定へ進む前に解放する
                del gain_reference, reference_transposed

            # 音色を反映した波形を参照ごとに作り直し、音量だけを別々に更新できる形へ戻す
            corrected = []
            for index, spectrum in enumerate(spectra):
                group_filters = filters[:, channel_boundaries[index] : channel_boundaries[index + 1]]
                estimated = spectrum @ group_filters
                corrected.append(transform.istft(estimated.transpose(2, 0, 1), k1=len(target)).T)
                del estimated
            corrected_spectrum = np.stack([transform.stft(group.T) for group in corrected], axis=-1)
            gains = np.stack(
                [
                    np.interp(transform.t(len(target)) * sample_rate, np.arange(len(target)), envelopes[:, index])
                    for index in range(len(reference_groups))
                ],
                axis=-1,
            )
            target_channels = target_spectrum.transpose(2, 0, 1)
            # 音量の反復更新では補正済みスペクトルが共通なので、複素共役を一度だけ求める
            corrected_conjugate = np.conj(corrected_spectrum)
            for _ in range(5):
                error = np.abs(target_channels - np.sum(corrected_spectrum * gains, axis=-1)) ** 2
                error_floor = np.maximum(np.median(error, axis=2, keepdims=True) * 0.01, 1e-14)
                weights = 1 / np.sqrt(np.maximum(error, error_floor))
                covariance = np.real(np.einsum('cfti,cftj,cft->tij', corrected_conjugate, corrected_spectrum, weights))
                cross = np.real(np.einsum('cfti,cft,cft->ti', corrected_conjugate, target_channels, weights))
                # 狭い帯域では別の声との偶然の一致が増えるため、通常は約139msを観測する
                ## 強力モードは約32msへ短くし、残す声への影響を許容して速い変化にも追従する
                gain_frames = 3 if is_aggressive is True else 13
                covariance = uniform_filter1d(covariance, size=gain_frames, axis=0)
                cross = uniform_filter1d(cross, size=gain_frames, axis=0)
                # 他の参照が説明する量を引いてから1本ずつ更新し、全参照の合計が入力へ合う音量を求める
                ## 音量は非負に保ち、極性の違いは窓全体で推定した音色係数に持たせる
                for _ in range(3):
                    for index in range(len(reference_groups)):
                        numerator = (
                            cross[:, index]
                            - np.sum(covariance[:, index, :] * gains, axis=1)
                            + covariance[:, index, index] * gains[:, index]
                        )
                        gains[:, index] = np.maximum(numerator / np.maximum(covariance[:, index, index], 1e-12), 0)
                del error, weights
            envelopes = np.stack(
                [
                    np.interp(np.arange(len(target)) / sample_rate, transform.t(len(target)), gains[:, index])
                    for index in range(len(reference_groups))
                ],
                axis=-1,
            )
            # 次の反復で大きな配列を作る前に、使い終えたスペクトルと重みの領域を再利用できるようにする
            del corrected_spectrum, corrected_conjugate
        # 参照ごとの音色と音量を合成し、全参照の適用範囲から外れたサンプルは保持する
        result = np.sum(np.stack(corrected, axis=-1) * envelopes[:, None, :], axis=-1)
        result[np.all(reference == 0, axis=1)] = 0
        return result.astype(np.float32)

    @staticmethod
    def blend(target: Audio, single: Audio, multiple: Audio, sample_rate: int, taps: int) -> Audio:
        """
        参照位置の切り替えと同時混在の推定を、局所的な残差から連続的に配合する。

        両方とも同じ入力から推定した波形なので、残差の比較は独立した品質検証ではありません。
        一方だけを選ぶと小さい別音の追加で選択が反転するため、配合率を連続値で求めます。

        Args:
            target (Audio): 入力窓の波形
            single (Audio): 参照位置を時間順に切り替えて推定した減算成分
            multiple (Audio): 同じ範囲で複数の参照位置を併用して推定した減算成分
            sample_rate (int): 各波形のサンプルレート
            taps (int): 配合率を求める最小区間の基準サンプル数

        Returns:
            Audio: 局所的な配合率を10msで滑らかにつないだ減算成分
        """

        # 大音量の別音がある帯域だけで配合を決めず、全帯域の残差の絶対値を足して比較する
        window_length = round(sample_rate * 2048 / 48000)
        hop_length = round(sample_rate * 512 / 48000)
        transform = SpectralTransform(sample_rate, window_length, hop_length)
        times = transform.t(len(target))
        single_error = transform.stft((target - single).T)
        multiple_error = transform.stft((target - multiple).T)
        difference = single_error - multiple_error
        block_length = max(taps * 4, round(sample_rate * 0.5))
        mixture = np.empty(len(target), dtype=np.float32)
        for first in range(0, len(target), block_length):
            stop = min(len(target), first + block_length)
            included = (times >= first / sample_rate) & (times < stop / sample_rate)
            original = single_error[:, :, included].ravel()
            delta = difference[:, :, included].ravel()

            def loss(gain: float) -> float:
                """
                指定した配合率で残るスペクトルの絶対値を合計する。

                Args:
                    gain (float): 複数位置の推定を使う割合

                Returns:
                    float: 全チャンネル・帯域・時刻の残差の絶対値の合計
                """

                return float(np.sum(np.abs(original - gain * delta)))

            # 一変数の最適化は SciPy に任せ、端点も比較して片方だけを使う解を残す
            optimum = cast(OptimizeResult, minimize_scalar(loss, bounds=(0, 1), method='bounded'))
            if optimum.success is False:
                raise RuntimeError(f'Mixture optimization failed: {optimum.message}')
            candidates = [0.0, float(optimum.x), 1.0]
            mixture[first:stop] = candidates[int(np.argmin([loss(value) for value in candidates]))]
        # 2つの倍率を同じ幅で滑らかにし、和で割って float32 の丸めによる音量差を取り除く
        prediction = np.zeros_like(target)
        total = np.zeros(len(target), dtype=np.float32)
        for estimate, factor in ((single, 1 - mixture), (multiple, mixture)):
            weight = uniform_filter1d(factor, size=max(1, round(sample_rate * 0.01)), mode='nearest')
            prediction += estimate * weight[:, None]
            total += weight
        prediction /= np.maximum(total[:, None], np.float32(1e-12))
        return prediction

"""整列済みの複数参照について、音量変化を別々に推定する比較用の処理。"""

import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from numpy.typing import NDArray
from scipy import signal
from scipy.ndimage import uniform_filter1d

from voisolate.audio import Audio


class ReferenceMixing:
    """
    複数の参照が同時に混ざる場合の、音色と参照ごとの音量変化を推定する。

    時間対応と適用範囲を外側で固定してから、混ざり方だけを比較するために使います。
    減算対象以外の声を削る場合もあるため、通常の音声処理とは独立した評価用の実装です。
    """

    @staticmethod
    def fit(target: Audio, references: list[Audio], sample_rate: int) -> Audio:
        """
        参照ごとに音量を変えながら、全参照から各出力チャンネルへの音色を推定する。

        Args:
            target (Audio): サンプルとチャンネルの2次元配列で表した入力波形
            references (list[Audio]): 入力と同じ長さへ整列した参照群 (チャンネル数は参照ごとに異なってよい)
            sample_rate (int): 全波形に共通するサンプルレート

        Returns:
            Audio: 全参照から推定した減算成分 (全参照が0のサンプルは0)
        """

        if len(references) == 0 or any(len(reference) != len(target) for reference in references):
            raise ValueError('At least one aligned reference with the same length as the target is required.')
        # 時間・周波数への分割と再構成は、通常の音色補正と同じ SciPy の処理を使う
        window_length = round(sample_rate * 2048 / 48000)
        hop_length = round(sample_rate * 512 / 48000)
        transform = signal.ShortTimeFFT.from_window(
            'hann', sample_rate, window_length, window_length - hop_length, scale_to='magnitude'
        )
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
                for _ in range(3):
                    estimated = np.einsum('ftc,fco->fto', gain_reference, filters)
                    error = np.sum(np.abs(target_spectrum - estimated) ** 2, axis=-1)
                    error_floor = np.maximum(np.median(error, axis=1, keepdims=True) * 0.01, 1e-14)
                    weights = 1 / np.sqrt(np.maximum(error, error_floor))
                    covariance = np.einsum('ftc,ftd,ft->fcd', np.conj(gain_reference), gain_reference, weights)
                    cross = np.einsum('ftc,fto,ft->fco', np.conj(gain_reference), target_spectrum, weights)
                    regularization = np.maximum(np.trace(covariance, axis1=-2, axis2=-1).real * 1e-5, 1e-12)
                    filters = np.linalg.solve(covariance + regularization[:, None, None] * np.eye(channels), cross)
            # 音色を反映した波形を参照ごとに作り直し、音量だけを別々に更新できる形へ戻す
            corrected = []
            for index, spectrum in enumerate(spectra):
                group_filters = filters[:, channel_boundaries[index] : channel_boundaries[index + 1]]
                estimated = np.einsum('ftc,fco->fto', spectrum, group_filters)
                corrected.append(transform.istft(estimated.transpose(2, 0, 1), k1=len(target)).T)
            corrected_spectrum = np.stack([transform.stft(group.T) for group in corrected], axis=-1)
            gains = np.stack(
                [
                    np.interp(transform.t(len(target)) * sample_rate, np.arange(len(target)), envelopes[:, index])
                    for index in range(len(reference_groups))
                ],
                axis=-1,
            )
            target_channels = target_spectrum.transpose(2, 0, 1)
            for _ in range(5):
                error = np.abs(target_channels - np.sum(corrected_spectrum * gains, axis=-1)) ** 2
                error_floor = np.maximum(np.median(error, axis=2, keepdims=True) * 0.01, 1e-14)
                weights = 1 / np.sqrt(np.maximum(error, error_floor))
                covariance = np.real(
                    np.einsum('cfti,cftj,cft->tij', np.conj(corrected_spectrum), corrected_spectrum, weights)
                )
                cross = np.real(np.einsum('cfti,cft,cft->ti', np.conj(corrected_spectrum), target_channels, weights))
                covariance = uniform_filter1d(covariance, size=3, axis=0)
                cross = uniform_filter1d(cross, size=3, axis=0)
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
            envelopes = np.stack(
                [
                    np.interp(np.arange(len(target)) / sample_rate, transform.t(len(target)), gains[:, index])
                    for index in range(len(reference_groups))
                ],
                axis=-1,
            )
        # 参照ごとの音色と音量を合成し、全参照の適用範囲から外れたサンプルは保持する
        result = np.sum(np.stack(corrected, axis=-1) * envelopes[:, None, :], axis=-1)
        result[np.all(reference == 0, axis=1)] = 0
        return result.astype(np.float32)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--aligned-reference', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    target, sample_rate = sf.read(arguments.input, dtype='float32', always_2d=True)
    references: list[Audio] = []
    for path in arguments.aligned_reference:
        reference, reference_rate = sf.read(path, dtype='float32', always_2d=True)
        if reference_rate != sample_rate:
            raise ValueError('Aligned reference sample rates must match the input.')
        references.append(np.asarray(reference, dtype=np.float32))
    prediction = ReferenceMixing.fit(np.asarray(target, dtype=np.float32), references, sample_rate)
    # 比較元の波形を上書きせず、独立した保存先へ同じレートと音量の残差を出力する
    arguments.output.parent.mkdir(parents=True, exist_ok=True)
    with arguments.output.open('xb') as destination:
        sf.write(destination, target - prediction, sample_rate, format='WAV', subtype='FLOAT')

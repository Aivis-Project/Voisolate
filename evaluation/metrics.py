"""清浄な発話と参照成分を使い、減算後の欠損と残留を別々に測る。"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import signal
from scipy.ndimage import uniform_filter1d


type Audio = NDArray[np.float32]


class AudioMetrics:
    """
    音声の選別と品質評価で共有する、候補に依存しない測定処理。
    """

    REVISION = '2026-09-13.2'
    BANDS = ((100, 1000), (1000, 4000), (4000, 8000), (8000, 16000))

    @staticmethod
    def spectrum(audio: Audio, sample_rate: int) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """
        チャンネル別の短時間パワースペクトルを返す。

        Args:
            audio (Audio): サンプル、チャンネルの順に並ぶ波形
            sample_rate (int): 波形のサンプルレート

        Returns:
            tuple[NDArray[np.float64], NDArray[np.float64]]: 周波数と、周波数・時刻・チャンネル順のパワー
        """

        # 末尾と短い入力も対象に含め、ステレオの逆相成分はパワーで評価する
        frame_length = 2048
        padded = np.pad(audio, ((0, max(0, frame_length - len(audio))), (0, 0)))
        frequencies, _, spectrum = signal.stft(
            padded.astype(np.float64),
            fs=sample_rate,
            nperseg=frame_length,
            noverlap=1536,
            axis=0,
            boundary='zeros',
            padded=True,
        )
        return frequencies, np.moveaxis(np.abs(spectrum) ** 2, -1, 1)

    @staticmethod
    def bandwidth(audio: Audio, sample_rate: int) -> float:
        """
        1〜2kHz の平均パワーに対して −60dB 以上の高域上端を測る。

        Args:
            audio (Audio): 選別対象の波形
            sample_rate (int): 波形のサンプルレート

        Returns:
            float: 250Hz 幅で平滑化した有効帯域の上端 (無音は 0Hz)
        """

        # 入力の長さに応じた Welch 法で、発話内のばらつきを平均する
        if len(audio) == 0 or float(np.max(np.abs(audio))) < 1e-7:
            return 0.0
        segment_length = min(4096, len(audio))
        frequencies, power = signal.welch(
            audio.astype(np.float64),
            fs=sample_rate,
            nperseg=segment_length,
            axis=0,
        )
        average_power = np.mean(power, axis=1)
        reference_power = float(np.mean(average_power[(frequencies >= 1000) & (frequencies < 2000)]))
        if reference_power < 1e-20:
            return 0.0
        # 途中に谷があっても、閾値以上の帯域が高域側で再開すればそこまで含める
        smooth_bins = max(1, round(250 / (sample_rate / segment_length)))
        smoothed = uniform_filter1d(average_power, size=smooth_bins)
        occupied = (frequencies >= 1000) & (smoothed >= reference_power * 1e-6)
        return float(frequencies[np.flatnonzero(occupied)[-1]]) if np.any(occupied) else 0.0

    @staticmethod
    def active_samples(audio: Audio, sample_rate: int) -> NDArray[np.bool_]:
        """
        清浄な主声の最大フレーム RMS から −40dB 以内の区間を抽出する。

        Args:
            audio (Audio): 清浄な主声の波形
            sample_rate (int): 波形のサンプルレート

        Returns:
            NDArray[np.bool_]: 音量比の計算対象とするサンプルのマスク
        """

        # 20ms の平均エネルギーを使い、波形のゼロ交差を無音と数えない
        sample_power = np.mean(audio.astype(np.float64) ** 2, axis=1)
        envelope = uniform_filter1d(sample_power, size=max(1, round(sample_rate * 0.02)))
        return envelope > max(float(np.max(envelope)) * 1e-4, 1e-14)

    @staticmethod
    def measure(clean: Audio, output: Audio, sample_rate: int, reference: Audio | None = None) -> dict[str, Any]:
        """
        既知の正規化ゲインを戻した出力を、清浄な主声と比較する。

        Args:
            clean (Audio): 減算や音声分離を通していない清浄な主声
            output (Audio): 時刻と一様な正規化ゲインを補正済みの評価出力
            sample_rate (int): 両波形に共通のサンプルレート
            reference (Audio | None): 混合に使った参照側の人声成分 (省略可能)

        Returns:
            dict[str, Any]: 帯域別の距離、欠損、振幅変化、全誤差、参照の残留推定値
        """

        if clean.shape != output.shape or len(clean) == 0:
            raise ValueError('Clean and output audio must have the same nonempty shape.')
        if not np.all(np.isfinite(output)):
            raise ValueError('Output audio contains nonfinite samples.')
        frequencies, clean_power = AudioMetrics.spectrum(clean, sample_rate)
        _, output_power = AudioMetrics.spectrum(output, sample_rate)
        active = AudioMetrics.active_samples(clean, sample_rate)
        clean_energy = float(np.sum(clean.astype(np.float64) ** 2))
        if clean_energy < 1e-14 or not np.any(active):
            raise ValueError('Clean audio must contain an audible utterance.')

        # 評価領域は清浄音声だけから決め、候補による無音化も必ず領域内へ残す
        floor = max(float(np.max(clean_power)) * 1e-8, 1e-20)
        clean_db = 10 * np.log10(np.maximum(clean_power, floor))
        output_db = 10 * np.log10(np.maximum(output_power, floor))
        support = clean_power >= max(float(np.max(clean_power)) * 1e-6, 1e-18)
        metrics: dict[str, Any] = {}
        bands = (*AudioMetrics.BANDS, (16000, min(22050, sample_rate // 2)))
        for lower, upper in bands:
            selected = (frequencies >= lower) & (frequencies < upper)
            band_support = support[selected]
            key = f'{lower}_{upper}'
            if not np.any(band_support):
                metrics[f'lsd_{key}_db'] = None
                metrics[f'missing_{key}_db'] = None
                metrics[f'local_missing_{key}_ratio'] = None
                continue
            difference = (output_db - clean_db)[selected][band_support]
            metrics[f'lsd_{key}_db'] = float(np.sqrt(np.mean(difference**2)))
            # 対数差の分布は補助値として残し、局所欠損は短い時間幅で別に測る
            metrics[f'missing_{key}_db'] = float(np.quantile(np.maximum(-difference, 0), 0.99))
            # 80ms ごとの減少量を、その帯域のピークに対して測る
            clean_envelope = np.sum(clean_power[selected], axis=(0, 2))
            output_envelope = np.sum(output_power[selected], axis=(0, 2))
            width = max(1, round(0.08 * sample_rate / 512))
            deficit = uniform_filter1d(np.maximum(clean_envelope - output_envelope, 0), size=width, mode='constant')
            band_peak = float(np.max(uniform_filter1d(clean_envelope, size=width, mode='constant')))
            metrics[f'local_missing_{key}_ratio'] = float(np.max(deficit) / max(band_peak, 1e-20))

        # 全体の一様な減衰は別指標に残し、候補に合わせたゲイン最適化を行わない
        clean_active = clean[active].astype(np.float64)
        output_active = output[active].astype(np.float64)
        voice_gain = float(np.sum(clean_active * output_active) / np.sum(clean_active**2))
        metrics['voice_gain_db'] = float(20 * np.log10(max(abs(voice_gain), 1e-12)))
        metrics['amplitude_error_db'] = abs(metrics['voice_gain_db'])
        metrics['output_level_change_db'] = float(
            10
            * np.log10(
                max(float(np.sum(output_active**2)), 1e-20) / float(np.sum(clean_active**2)),
            )
        )
        error = output.astype(np.float64) - clean.astype(np.float64)
        metrics['full_error_db'] = float(10 * np.log10(max(float(np.sum(error**2)), 1e-20) / clean_energy))
        metrics['peak'] = float(np.max(np.abs(output)))

        # 正解の参照成分への単一射影で残留を推定し、非線形な残渣は全誤差で補う
        if reference is not None:
            if reference.shape != clean.shape:
                raise ValueError('Reference component must have the same shape as clean audio.')
            reference_double = reference.astype(np.float64)
            reference_energy = float(np.sum(reference_double**2))
            projection = float(np.sum(error * reference_double))
            residual_energy = projection**2 / max(reference_energy, 1e-20)
            metrics['reference_residual_db'] = float(10 * np.log10(max(residual_energy, 1e-20) / clean_energy))
        return metrics

    @staticmethod
    def thresholds(rows: list[dict[str, Any]]) -> dict[str, float]:
        """
        歌なし基準の発話ごとの測定値から、各指標の95%点を得る。

        Args:
            rows (list[dict[str, Any]]): 歌なし BGM と清浄な発話を音声分離した測定結果

        Returns:
            dict[str, float]: 主判定に使う各指標の上限
        """

        # 16kHz 超の補助帯域は入力素材の帯域制限が異なるため主判定から分ける
        keys = ['amplitude_error_db', 'full_error_db']
        for lower, upper in AudioMetrics.BANDS:
            keys.extend(
                (f'lsd_{lower}_{upper}_db', f'missing_{lower}_{upper}_db', f'local_missing_{lower}_{upper}_ratio')
            )
        limits: dict[str, float] = {}
        for key in keys:
            values = [row[key] for row in rows if row.get(key) is not None]
            if len(values) > 0:
                limits[key] = float(np.quantile(values, 0.95))
        return limits

    @staticmethod
    def passes(metrics: dict[str, Any], thresholds: dict[str, float]) -> bool:
        """
        同じ上限の AND 条件で、基準と候補の発話を判定する。

        Args:
            metrics (dict[str, Any]): 1発話の測定値
            thresholds (dict[str, float]): 歌なし基準から固定した上限

        Returns:
            bool: すべての主指標が存在し、上限以下であるか
        """

        return len(thresholds) > 0 and all(
            metrics.get(key) is not None and metrics[key] <= upper for key, upper in thresholds.items()
        )

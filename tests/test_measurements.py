"""帯域の谷と、正規化で隠してはいけない音量変化の回帰試験。"""

import numpy as np
from scipy import signal

from evaluation.metrics import AudioMetrics


def test_bandwidth_continues_after_a_spectral_gap() -> None:
    """5〜9kHz に谷があっても、20kHz までの高域を測定へ含める。

    Args:
        None。
    Returns:
        None。
    """
    sample_rate = 44100
    audio = np.random.default_rng(123).normal(0, 0.1, (sample_rate * 3, 1)).astype(np.float32)
    audio = signal.sosfiltfilt(
        signal.butter(8, [5000, 9000], btype='bandstop', fs=sample_rate, output='sos'), audio, axis=0
    )
    audio = signal.sosfiltfilt(signal.butter(12, 20000, fs=sample_rate, output='sos'), audio, axis=0)
    bandwidth = AudioMetrics.bandwidth(audio.astype(np.float32), sample_rate)
    assert 19500 < bandwidth < 21200


def test_attenuation_remains_in_measurement() -> None:
    """一様な減衰を指標が自由な音量合わせで消さず、その大きさを返す。

    Args:
        None。
    Returns:
        None。
    """
    sample_rate = 44100
    clean = np.random.default_rng(124).normal(0, 0.1, (sample_rate, 1)).astype(np.float32)
    metrics = AudioMetrics.measure(clean, clean * np.float32(0.5), sample_rate)
    assert abs(metrics['amplitude_error_db'] - 6.0206) < 0.001
    assert metrics['local_missing_4000_8000_ratio'] > 0.7

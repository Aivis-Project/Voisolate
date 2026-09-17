"""参照減算で使う短時間フーリエ変換を、複数フレームずつ計算する。"""

import numpy as np
from numpy.typing import NDArray
from scipy import fft, signal


class SpectralTransform:
    """
    SciPy と同じ窓・位相・加算順で、実数音声の変換と再構成を行う。

    ShortTimeFFT はフレームごとに Python から FFT を呼ぶため、多数のスレッドでは GIL の待ち合わせが増えます。
    窓の定義と FFT は SciPy に任せ、フレームをまとめる処理と再構成時の加算だけを NumPy で行います。
    一度に扱うフレーム数を制限し、音声の長さに比例する作業領域の増加も抑えます。
    """

    def __init__(self, sample_rate: int, window_length: int, hop_length: int) -> None:
        """
        音色・音量の推定に使う Hann 窓と、逆変換用の窓を用意する。

        Args:
            sample_rate (int): 波形のサンプルレート
            window_length (int): 1フレームのサンプル数
            hop_length (int): 隣り合うフレームの開始位置の間隔
        """

        self._transform = signal.ShortTimeFFT.from_window(
            'hann', sample_rate, window_length, window_length - hop_length, scale_to='magnitude'
        )

    def stft(self, audio: NDArray[np.float32 | np.float64]) -> NDArray[np.complex128]:
        """
        チャンネルごとの波形を、周波数・時刻の順に並ぶ複素スペクトルへ変換する。

        Args:
            audio (NDArray[np.float32 | np.float64]): チャンネルとサンプルの2次元波形

        Returns:
            NDArray[np.complex128]: チャンネル・周波数・時刻の3次元スペクトル
        """

        transform = self._transform
        first_frame, last_frame = transform.p_range(audio.shape[-1])
        first_sample = first_frame * transform.hop - transform.m_num_mid
        last_sample = first_sample + (last_frame - first_frame) * transform.hop + transform.m_num
        # SciPy と同じ位置へゼロを足し、音声の端をまたぐフレームも同じサンプル配置にする
        padded = np.pad(
            audio[:, max(first_sample, 0) : min(last_sample, audio.shape[-1])],
            ((0, 0), (-min(first_sample, 0), max(last_sample - audio.shape[-1], 0))),
        )
        windows = np.lib.stride_tricks.sliding_window_view(padded, transform.m_num, axis=-1)
        spectrum = np.empty((audio.shape[0], transform.f_pts, last_frame - first_frame), dtype=np.complex128)
        # FFT をまとめて呼び、GIL の獲得と解放に費やす時間を減らす
        ## 全フレームを一括展開すると作業領域が増えるため、32フレームずつ処理する
        for first in range(0, last_frame - first_frame, 32):
            last = min(first + 32, last_frame - first_frame)
            frames = windows[:, first * transform.hop : last * transform.hop : transform.hop] * transform.win
            frames = np.roll(frames, -transform.m_num_mid, axis=-1)
            spectrum[:, :, first:last] = np.asarray(fft.rfft(frames, n=transform.mfft, axis=-1)).swapaxes(-1, -2)
        return spectrum

    def istft(self, spectrum: NDArray[np.complex128], *, k1: int) -> NDArray[np.float64]:
        """
        重なったフレームを元の時刻順に足し、指定した長さの波形へ戻す。

        Args:
            spectrum (NDArray[np.complex128]): チャンネル・周波数・時刻の3次元スペクトル
            k1 (int): 復元するサンプル数

        Returns:
            NDArray[np.float64]: チャンネルとサンプルの2次元波形
        """

        transform = self._transform
        first_frame = transform.p_min
        last_frame = min(transform.p_max(k1), spectrum.shape[-1] + transform.p_min)
        audio = np.zeros(
            (spectrum.shape[0], (last_frame - first_frame) * transform.hop + transform.m_num), dtype=np.float64
        )
        for first in range(first_frame, last_frame, 32):
            last = min(first + 32, last_frame)
            selected = spectrum[:, :, first - transform.p_min : last - transform.p_min].swapaxes(-1, -2)
            frames = np.asarray(fft.irfft(selected, n=transform.mfft, axis=-1))
            frames = np.roll(frames, transform.m_num_mid, axis=-1) * transform.dual_win
            # フレーム内を開始間隔ごとに分け、同じ部分に属する重ならない区間をまとめて足す
            ## 後ろの部分から処理すると、各出力サンプルへの加算順が SciPy と同じ古いフレーム順になる
            for block in range((transform.m_num - 1) // transform.hop, -1, -1):
                start = (first - first_frame + block) * transform.hop
                target = audio[:, start : start + (last - first) * transform.hop].reshape(
                    len(audio), last - first, transform.hop
                )
                part = frames[:, :, block * transform.hop : min((block + 1) * transform.hop, transform.m_num)]
                target[:, :, : part.shape[-1]] += part
        first_sample = transform.m_num_mid - first_frame * transform.hop
        return audio[:, first_sample : first_sample + k1]

    def t(self, frames: int) -> NDArray[np.float64]:
        """
        各フレームの中心時刻を SciPy の定義から求める。

        Args:
            frames (int): 入力波形のサンプル数

        Returns:
            NDArray[np.float64]: スペクトルの時刻軸に対応する秒数
        """

        return self._transform.t(frames)

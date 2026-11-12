"""2つのモデル出力を、音声全体を読み込まずに周波数ごとの最小値で合成する。"""

from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import fft
from scipy.signal import get_window

from voisolate.audio import Audio, AudioSource
from voisolate.progress import DetailedProgressCallback, ProgressUpdate, report_progress


# audio-separator の min_fft と同じ変換条件 (2048点の周期 Hann 窓、1024サンプル間隔、中央合わせ)
FFT_LENGTH = 2048
HOP_LENGTH = 1024
# 1回の合成で扱うフレーム数。約48秒分で、作業領域は入力2本分でも 100MB 程度に収まる
BLOCK_FRAMES = 2048


def combine_min_fft(
    first_path: Path,
    second_path: Path,
    target_path: Path,
    *,
    on_progress_detail: DetailedProgressCallback | None = None,
) -> int:
    """
    2つの音声を短時間フーリエ変換し、周波数ごとに振幅の小さい方を選んで波形へ戻す。

    audio-separator の Ensembler (min_fft) と同じ窓・間隔・選択規則で、結果は同じ波形になります。
    Ensembler は音声全体のスペクトルを何組も同時に保持するため、2時間を超える入力ではメモリ不足で停止します。
    ここでは両方のファイルからフレームの区画を順に読み、確定した区間から float32 WAV へ書き出します。

    Args:
        first_path (Path): 1つ目のモデル出力 (振幅が同じ場合はこちらを採用する)
        second_path (Path): 2つ目のモデル出力 (1つ目と同じサンプルレート)
        target_path (Path): 合成した波形 (長い方の入力と同じ長さ) の保存先。完成後にだけ配置する
        on_progress_detail (DetailedProgressCallback | None): 処理済みフレーム数の通知先

    Returns:
        int: 合成した波形のサンプルレート
    """

    temporary_path = target_path.with_name(f'{target_path.name}.part')
    with (
        AudioSource(first_path) as first,
        AudioSource(second_path) as second,
        sf.SoundFile(
            temporary_path,
            mode='w',
            samplerate=first.sample_rate,
            channels=first.channels,
            format='WAV',
            subtype='FLOAT',
        ) as target,
    ):
        if first.sample_rate != second.sample_rate:
            raise RuntimeError('Model outputs have different sample rates.')
        if first.channels != second.channels:
            raise RuntimeError('Model outputs have different channel counts.')
        frames = max(first.frames, second.frames)
        channels = first.channels
        half = FFT_LENGTH // 2
        # Ensembler (librosa) は末尾のフレームを 1 + frames // hop で打ち切るため、最後の半窓は1枚の窓の裾だけで再構成される
        ## 選択で変わったスペクトルはその裾で割ると数倍に跳ねるので、末尾を無音で覆うフレームを1つ足して2枚の窓で再構成する
        total_blocks = 2 + frames // HOP_LENGTH
        window = np.asarray(get_window('hann', FFT_LENGTH, fftbins=True), dtype=np.float64)
        synthesis_window = window.astype(np.float32)
        window_square = synthesis_window * synthesis_window
        # 直前の区画で確定しなかった末尾 (次の区画の先頭フレームと重なる部分) を持ち越す
        carry_audio = np.zeros((HOP_LENGTH, channels), dtype=np.float32)
        carry_weight = np.zeros(HOP_LENGTH, dtype=np.float32)
        report_progress(on_progress_detail, ProgressUpdate('ensemble', 0, total_blocks, 'frames'))
        for block_start in range(0, total_blocks, BLOCK_FRAMES):
            block_stop = min(block_start + BLOCK_FRAMES, total_blocks)
            block_frames = block_stop - block_start
            # 音声の外側は無音で読めるので、librosa の中央合わせと同じフレーム配置になる
            sample_start = block_start * HOP_LENGTH - half
            sample_stop = sample_start + (block_frames - 1) * HOP_LENGTH + FFT_LENGTH
            spectra = [_stft(source.read(sample_start, sample_stop), window) for source in (first, second)]
            # 周波数ごとに振幅の小さい方を採用し、同じ振幅なら1つ目を残す
            selected = np.where(np.abs(spectra[1]) < np.abs(spectra[0]), spectra[1], spectra[0])
            del spectra
            synthesized = np.asarray(fft.irfft(selected, n=FFT_LENGTH, axis=-1), dtype=np.float32) * synthesis_window
            del selected
            # 隣り合うフレームは半分ずつ重なるので、前半と後半を1行ずつずらして足し合わせる
            rows = block_frames + 1
            audio = np.zeros((rows, HOP_LENGTH, channels), dtype=np.float32)
            weight = np.zeros((rows, HOP_LENGTH), dtype=np.float32)
            audio[:-1] += synthesized[:, :, :HOP_LENGTH].transpose(1, 2, 0)
            audio[1:] += synthesized[:, :, HOP_LENGTH:].transpose(1, 2, 0)
            weight[:-1] += window_square[:HOP_LENGTH]
            weight[1:] += window_square[HOP_LENGTH:]
            audio[0] += carry_audio
            weight[0] += carry_weight
            del synthesized
            # 最後の区画以外は、次の区画の先頭フレームと重なる最終行を持ち越す
            if block_stop < total_blocks:
                carry_audio = audio[-1]
                carry_weight = weight[-1]
                audio = audio[:-1]
                weight = weight[:-1]
            audio = audio.reshape(-1, channels)
            weight = weight.reshape(-1)
            nonzero = weight > np.finfo(np.float32).tiny
            audio[nonzero] /= weight[nonzero, None]
            # 中央合わせで足した先頭の半窓分を除き、入力の長さに収まる範囲だけを書き込む
            output_start = block_start * HOP_LENGTH - half
            first_index = max(output_start, 0)
            last_index = min(output_start + len(audio), frames)
            if last_index > first_index:
                target.write(audio[first_index - output_start : last_index - output_start])
            report_progress(on_progress_detail, ProgressUpdate('ensemble', block_stop, total_blocks, 'frames'))
    temporary_path.replace(target_path)
    report_progress(
        on_progress_detail, ProgressUpdate('ensemble', total_blocks, total_blocks, 'frames', status='completed')
    )
    return first.sample_rate


def _stft(audio: Audio, window: np.ndarray) -> np.ndarray:
    """
    区画の波形を、チャンネル・フレーム・周波数の順に並ぶ複素スペクトルへ変換する。

    Args:
        audio (Audio): サンプルとチャンネルの2次元波形 (フレーム間隔の整数倍と窓長を足した長さ)
        window (np.ndarray): 解析に使う float64 の窓

    Returns:
        np.ndarray: librosa と同じ complex64 のスペクトル
    """

    frames = np.lib.stride_tricks.sliding_window_view(audio.T, FFT_LENGTH, axis=-1)[:, ::HOP_LENGTH]
    # librosa は float64 の窓を掛けて倍精度で変換し、結果を complex64 に落とす
    return np.asarray(fft.rfft(frames * window, axis=-1), dtype=np.complex64)

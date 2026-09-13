"""元のサンプル配置を保ちながら、音声を必要な区間だけ読み出す。"""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Self

import numpy as np
import soundfile as sf
import soxr
from numpy.typing import NDArray


type Audio = NDArray[np.float32]


class AudioSource:
    """
    ファイルと NumPy 波形に、区間読み出しと一時デコードの処理を提供する。
    """

    def __init__(self, source: str | Path | Audio, sample_rate: int | None = None) -> None:
        """
        音声を開き、形状とサンプルレートを確認する。

        Args:
            source (str | Path | Audio): 音声ファイル、またはサンプル順の1次元か2次元の float32 波形
            sample_rate (int | None): NumPy 波形のサンプルレート (ファイルでは指定不要)
        """

        # 配列は呼び出し元が所有し、区間読み出し時にコピーして変更から保護する
        self._array: Audio | None = None
        # ファイルのハンドルは read() のシーク位置を保持し、close() で閉じる
        self._file: sf.SoundFile | None = None
        # libsndfile で読めない形式だけ、一時 WAV の寿命をこのインスタンスで管理する
        self._temporary: TemporaryDirectory[str] | None = None
        # ファイル由来の結果に、呼び出し元が指定した参照の所在を付ける
        self.path: Path | None = None
        if isinstance(source, np.ndarray):
            if sample_rate is None or sample_rate < 8000:
                raise ValueError('A sample rate of at least 8000 Hz is required for array input.')
            if source.ndim not in (1, 2) or len(source) == 0:
                raise ValueError('Audio must be a nonempty array of samples, optionally with channels.')
            if source.dtype != np.float32 or not np.all(np.isfinite(source)):
                raise ValueError('Array input must contain finite float32 samples.')
            array = source[:, None] if source.ndim == 1 else source
            if array.shape[1] == 0:
                raise ValueError('Audio must have at least one channel.')
            self._array = array
            self.sample_rate = sample_rate
            self.frames = len(array)
            self.channels = array.shape[1]
        else:
            self.path = Path(source).resolve()
            if self.path.is_file() is False:
                raise FileNotFoundError(self.path)
            try:
                self._file = sf.SoundFile(self.path)
            except sf.LibsndfileError:
                # FFmpeg にはデコードだけを任せ、レートとチャンネル数は元のまま保つ
                self._temporary = TemporaryDirectory(prefix='voisolate-decode-')
                decoded_path = Path(self._temporary.name) / 'decoded.wav'
                try:
                    subprocess.run(
                        [
                            'ffmpeg',
                            '-v',
                            'error',
                            '-nostdin',
                            '-i',
                            str(self.path),
                            '-map',
                            '0:a:0',
                            '-vn',
                            '-c:a',
                            'pcm_f32le',
                            str(decoded_path),
                        ],
                        capture_output=True,
                        check=True,
                    )
                    self._file = sf.SoundFile(decoded_path)
                except (OSError, subprocess.CalledProcessError, sf.LibsndfileError):
                    self._temporary.cleanup()
                    self._temporary = None
                    raise
            self.sample_rate = self._file.samplerate
            self.frames = self._file.frames
            self.channels = self._file.channels
            if self.frames == 0 or self.sample_rate < 8000:
                self.close()
                raise ValueError('Audio must be nonempty and have a sample rate of at least 8000 Hz.')

    def __enter__(self) -> Self:
        """
        with 文で音声の使用を開始する。

        Returns:
            Self: この音声ソース
        """

        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        with 文を抜けるときにファイルと一時波形を閉じる。

        Args:
            exception_type (type[BaseException] | None): 発生した例外の型
            exception (BaseException | None): 発生した例外
            traceback (TracebackType | None): 例外のトレースバック
        """

        self.close()

    def close(self) -> None:
        """
        開いているファイルと、このソースが作った一時波形を解放する。
        """

        if self._file is not None:
            self._file.close()
            self._file = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def read(self, start: int, stop: int) -> Audio:
        """
        サンプル番号で区間を読み、入力の外側だけを無音で埋める。

        Args:
            start (int): 読み出し開始サンプル (負数も指定可能)
            stop (int): 読み出し終了サンプル (このサンプルは含まない)

        Returns:
            Audio: 指定した長さの float32 波形
        """

        if stop < start:
            raise ValueError('The end sample must not precede the start sample.')
        output = np.zeros((stop - start, self.channels), dtype=np.float32)
        source_start = max(0, start)
        source_stop = min(self.frames, stop)
        if source_stop <= source_start:
            return output
        # ファイルを開いたまま必要な範囲だけ読むため、長尺入力でも波形を常駐させない
        if self._array is not None:
            chunk = self._array[source_start:source_stop]
        elif self._file is not None:
            # Vorbis は連続したシークでデコーダーの残りが混ざるため、先頭へ戻してから目的位置へ進む
            ## 末尾の短い読み出しだけでなく、長さが合う区間でもサンプル位置がずれる
            if self._file.format == 'OGG':
                self._file.seek(0)
            self._file.seek(source_start)
            chunk = self._file.read(source_stop - source_start, dtype='float32', always_2d=True)
        else:
            raise ValueError('The audio source is closed.')
        if not np.all(np.isfinite(chunk)):
            raise ValueError('Audio contains nonfinite samples.')
        output[source_start - start : source_stop - start] = chunk
        return output

    def read_resampled(self, start_seconds: float, frames: int, sample_rate: int) -> Audio:
        """
        開始時刻を保ち、区間だけを指定レートへ変換する。

        Args:
            start_seconds (float): 元音声での開始時刻
            frames (int): 変換後に必要なサンプル数
            sample_rate (int): 変換先のサンプルレート

        Returns:
            Audio: 指定した長さとレートの float32 波形
        """

        if sample_rate == self.sample_rate:
            return self.read(round(start_seconds * sample_rate), round(start_seconds * sample_rate) + frames)
        # 前後の余白も変換してから切り出し、区間ごとのリサンプラーの端の影響を小さくする
        margin = 256
        source_start = round(start_seconds * self.sample_rate)
        source_length = round(frames * self.sample_rate / sample_rate)
        chunk = self.read(source_start - margin, source_start + source_length + margin)
        resampled = soxr.resample(chunk, self.sample_rate, sample_rate, quality='HQ').astype(np.float32)
        offset = round(margin * sample_rate / self.sample_rate)
        return resampled[offset : offset + frames]

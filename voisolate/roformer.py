"""Mel-Band Roformer による音声分離を、再利用可能なモデルとして提供する。"""

from __future__ import annotations

import gc
import inspect
import logging
import os
import platform
import sys
import threading
import time
from collections import deque
from collections.abc import Generator, Iterable, Iterator, Sized
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from typing import IO, TYPE_CHECKING, Any, Literal, cast

import av
import numpy as np
import soundfile as sf
import soxr
import torch
from huggingface_hub import hf_hub_download
from ml_collections import ConfigDict

from voisolate.audio import AudioSource
from voisolate.progress import DetailedProgressCallback, ProgressUpdate, report_progress


if TYPE_CHECKING:
    from audio_separator.separator import Separator
    from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator


type RoformerMode = Literal['separate', 'denoise']


# 工程名、通知先、デバイスに加え、分割推論では完了済みチャンク数の下駄と全区画の総数を持つ
_MODEL_PROGRESS: ContextVar[tuple[RoformerMode, DetailedProgressCallback | None, str, int, int | None] | None] = (
    ContextVar(
        'voisolate_model_progress',
        default=None,
    )
)


CACHE_DIR_ENV_VAR = 'VOISOLATE_CACHE_DIR'
OUTPUT_SAMPLE_RATE = 44100
# audio-separator の Separator.__init__() 呼び出し中に環境変数を一時退避する際の競合を防ぐロック
_AUDIO_SEPARATOR_ENV_LOCK = threading.Lock()

# キャッシュファイル単位の待機ロックは OS ごとに別のモジュールで提供されるため、ロックと解放を OS ごとに定義する
if sys.platform == 'win32':
    import msvcrt

    def _lock_cache_file_blocking(file: IO[bytes]) -> None:
        """
        キャッシュ用のロックファイルの先頭1バイトを、取得できるまで待機して排他ロックする。
        `msvcrt.LK_LOCK` は 10秒でタイムアウトするため、非ブロッキングロックを短い間隔で再試行する。

        Args:
            file (IO[bytes]): ロックするファイル
        """

        while True:
            file.seek(0)
            try:
                msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                return
            except OSError:
                time.sleep(0.1)

    def _unlock_cache_file(file: IO[bytes]) -> None:
        """
        _lock_cache_file_blocking() でロックしたファイルを解放する。

        Args:
            file (IO[bytes]): 解放するファイル
        """

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_cache_file_blocking(file: IO[bytes]) -> None:
        """
        キャッシュ用のロックファイル全体を、取得できるまで待機して排他ロックする。

        Args:
            file (IO[bytes]): ロックするファイル
        """

        fcntl.flock(file.fileno(), fcntl.LOCK_EX)

    def _unlock_cache_file(file: IO[bytes]) -> None:
        """
        _lock_cache_file_blocking() でロックしたファイルを解放する。

        Args:
            file (IO[bytes]): 解放するファイル
        """

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


@contextmanager
def _cache_file_lock(lock_path: Path) -> Generator[None]:
    """
    複数プロセス・スレッドが同じキャッシュファイルへ同時にダウンロードしないよう、ファイル単位で直列化する。
    ロックファイル自体は削除せず残し、待機中の別プロセスとの inode 食い違いを防ぐ。

    Args:
        lock_path (Path): ロックに使うファイルのパス
    """

    with lock_path.open('a+b') as lock_file:
        # Windows の msvcrt.locking() は空ファイルの先頭1バイトもロックできるが、サイズ0での挙動差を避けるため1バイト確保する
        if lock_file.tell() == 0:
            lock_file.write(b'\x00')
            lock_file.flush()
        _lock_cache_file_blocking(lock_file)
        try:
            yield
        finally:
            _unlock_cache_file(lock_file)


@contextmanager
def _without_audio_separator_model_dir_env() -> Generator[None]:
    """`audio-separator` の `Separator.__init__()` が環境変数 `AUDIO_SEPARATOR_MODEL_DIR` で `model_file_dir` 引数を上書きする挙動を防ぐため、初期化の間だけ該当変数を一時退避する。"""

    with _AUDIO_SEPARATOR_ENV_LOCK:
        previous_value = os.environ.pop('AUDIO_SEPARATOR_MODEL_DIR', None)
        try:
            yield
        finally:
            if previous_value is not None:
                os.environ['AUDIO_SEPARATOR_MODEL_DIR'] = previous_value


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    """
    分離モデルの重みを保存するキャッシュフォルダを解決する。
    明示的な引数、環境変数 `VOISOLATE_CACHE_DIR`、既定の `$XDG_CACHE_HOME/voisolate` (未設定時は `~/.cache/voisolate`) の順に採用する。

    Args:
        cache_dir (str | Path | None): 明示的に指定するキャッシュフォルダ (省略時は環境変数または既定値を使う)

    Returns:
        Path: モデルキャッシュの保存先ディレクトリ
    """

    if cache_dir is not None:
        return Path(cache_dir).expanduser()
    env_cache_dir = os.getenv(CACHE_DIR_ENV_VAR, '').strip()
    if env_cache_dir != '':
        return Path(env_cache_dir).expanduser()
    xdg_cache_home = os.getenv('XDG_CACHE_HOME', '').strip()
    base_cache_dir = Path(xdg_cache_home).expanduser() if xdg_cache_home != '' else Path.home() / '.cache'
    return base_cache_dir / 'voisolate'


NORMALIZATION_THRESHOLD = 0.9
# Apple Silicon (MPS) の注意機構はチャンク長の2乗の作業領域を実際に確保するため、既定の12秒のチャンクでは 13GB を超える
## 5.1秒 (512フレーム) なら 2.2GB に収まり、出力の差は既定比で約 -40dB にとどまる (CUDA は省メモリの注意機構が使えるので既定のまま)
MPS_SEGMENT_SIZE = 512
# audio-separator は入力全体と全長の作業配列を同時に持つため、長い入力はこの長さの区画ごとに推論する
## 区画の境界はモデルのチャンク間隔にそろえ、余白を付けて推論するので、一括推論と同じ出力になる
SEGMENT_SECONDS = 1200
AMPLIFICATION_THRESHOLD = 0.0

BIG_BETA7_REPOSITORY = 'pcunwa/Mel-Band-Roformer-big'
BIG_BETA7_MODEL_FILENAME = 'melband_roformer_big_beta7.ckpt'
BIG_BETA7_CONFIG_FILENAME = 'config_melbandroformer_big_beta7.yaml'

BLEED_SUPPRESSOR_MODEL_FILENAME = 'mel_band_roformer_bleed_suppressor_v1.ckpt'


@dataclass(frozen=True, slots=True)
class RoformerModeConfig:
    """モードごとのモデル名と、取り出す音声ステムを保持する。"""

    model_name: str
    output_stem: str
    hugging_face_repo_id: str | None = None
    hugging_face_files: tuple[tuple[str, str], ...] = ()


ROFORMER_MODE_CONFIGS: dict[RoformerMode, RoformerModeConfig] = {
    'separate': RoformerModeConfig(
        model_name=BIG_BETA7_MODEL_FILENAME,
        output_stem='Vocals',
        hugging_face_repo_id=BIG_BETA7_REPOSITORY,
        hugging_face_files=(
            ('big_beta7.ckpt', BIG_BETA7_MODEL_FILENAME),
            ('big_beta7.yaml', BIG_BETA7_CONFIG_FILENAME),
        ),
    ),
    'denoise': RoformerModeConfig(
        model_name=BLEED_SUPPRESSOR_MODEL_FILENAME,
        output_stem='Bleed',
    ),
}


def _resample_file(source_path: Path, target_path: Path, sample_rate: int, frames: int) -> None:
    """
    音声ファイルを区間ごとにリサンプルし、指定のサンプル数にそろえた float32 WAV へ書き出す。

    Args:
        source_path (Path): 読み出す音声
        target_path (Path): 書き出す WAV
        sample_rate (int): 出力のサンプルレート
        frames (int): 出力のサンプル数 (足りない分は無音で埋め、余る分は切り詰める)
    """

    with (
        sf.SoundFile(source_path) as source,
        sf.SoundFile(
            target_path, mode='w', samplerate=sample_rate, channels=source.channels, format='WAV', subtype='FLOAT'
        ) as target,
    ):
        # librosa.load と同じ soxr の HQ 設定で、逐次処理でも一括処理と同じサンプルになる
        resampler = soxr.ResampleStream(source.samplerate, sample_rate, source.channels, dtype='float32')
        remaining = source.frames
        written = 0
        while remaining > 0:
            chunk = source.read(min(remaining, source.samplerate * 30), dtype='float32', always_2d=True)
            if len(chunk) == 0:
                break
            remaining -= len(chunk)
            converted = np.asarray(resampler.resample_chunk(chunk, last=remaining <= 0), dtype=np.float32)
            converted = converted[: max(0, frames - written)]
            target.write(converted)
            written += len(converted)
        # リサンプルの端数で1サンプル前後ずれた分は、後段が期待する長さに無音で合わせる
        if written < frames:
            target.write(np.zeros((frames - written, source.channels), dtype=np.float32))


def _uses_mps() -> bool:
    """
    audio-separator と同じ判定で、推論が Apple Silicon の MPS で行われるかを返す。

    Returns:
        bool: CUDA がなく MPS が使える場合は True
    """

    if torch.cuda.is_available():
        return False
    return bool(hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and platform.processor() == 'arm')


def _count_chunks(length: int, chunk_size: int, step: int) -> int:
    """
    audio-separator の Roformer 推論が並べるチャンク数を、同じ規則で数える。

    チャンクは間隔ごとに置き、残りがチャンク1つに満たなくなった時点で末尾に合わせた1つを足して終わる
    (audio-separator 0.46 以降の非公開の配置関数と同じ規則。0.45 以前は間隔ごとに末尾まで並べるだけなので呼び出し側で数える)。

    Args:
        length (int): 推論する音声のサンプル数
        chunk_size (int): 1チャンクのサンプル数
        step (int): チャンクの開始位置の間隔

    Returns:
        int: 推論で処理するチャンク数
    """

    count = 0
    last_start = -1
    for offset in range(0, length, step):
        if offset + chunk_size >= length:
            tail_start = max(length - chunk_size, 0)
            if last_start != tail_start:
                count += 1
            break
        count += 1
        last_start = offset
    return count


def _copy_range(source_path: Path, target_path: Path, start: int, stop: int) -> None:
    """
    音声ファイルの指定区間を、同じ形式の float32 WAV へ区間ごとに書き出す。

    Args:
        source_path (Path): 読み出す音声
        target_path (Path): 書き出す WAV
        start (int): 開始サンプル
        stop (int): 終了サンプル (含まない)
    """

    with (
        sf.SoundFile(source_path) as source,
        sf.SoundFile(
            target_path, mode='w', samplerate=source.samplerate, channels=source.channels, format='WAV', subtype='FLOAT'
        ) as target,
    ):
        source.seek(start)
        remaining = stop - start
        while remaining > 0:
            chunk = source.read(min(remaining, source.samplerate * 30), dtype='float32', always_2d=True)
            if len(chunk) == 0:
                break
            target.write(chunk)
            remaining -= len(chunk)


@cache
def _load_separator_class() -> type[Separator]:
    """
    Big Beta 7 を公開モデル一覧へ追加した `Separator` の派生クラスを返す。

    Returns:
        type[Separator]: Big Beta 7 と標準モデルを扱える `Separator` の派生クラス
    """

    # audio-separator は未使用の ONNX モデルのためにランタイムを必須でインポートするが、
    ## Voisolate が使う MDXC は PyTorch だけで推論するため、onnxruntime を必須依存にしない
    missing_runtime = False
    try:
        __import__('onnxruntime')
    except ModuleNotFoundError as exception:
        if exception.name != 'onnxruntime':
            raise
        sys.modules['onnxruntime'] = ModuleType('onnxruntime')
        missing_runtime = True
    try:
        from audio_separator.separator import Separator
    finally:
        if missing_runtime:
            del sys.modules['onnxruntime']

    class LocalModelSeparator(Separator):
        """公開一覧に含まれない Big Beta 7 をローカルキャッシュから扱えるようにする。"""

        def setup_accelerated_inferencing_device(self) -> None:
            """
            MDXC の PyTorch 転送先を、ONNX Runtime に依存せず選ぶ。
            """

            system_info = self.get_system_info()
            self.torch_device_cpu = torch.device('cpu')
            self.torch_device_mps = None
            if torch.cuda.is_available():
                self.torch_device = torch.device('cuda')
            elif (
                hasattr(torch.backends, 'mps') and torch.backends.mps.is_available() and system_info.processor == 'arm'
            ):
                self.torch_device_mps = torch.device('mps')
                self.torch_device = self.torch_device_mps
            else:
                self.torch_device = self.torch_device_cpu
            self.onnx_execution_provider = None

        def list_supported_model_files(self) -> dict[str, dict[str, dict[str, object]]]:
            """
            Big Beta 7 を MDXC の対応モデル表へ追加する。

            Returns:
                dict[str, dict[str, dict[str, object]]]: モデル種別ごとの対応モデル表
            """

            supported_model_files = cast(
                dict[str, dict[str, dict[str, object]]],
                super().list_supported_model_files(),
            )
            supported_model_files.setdefault('MDXC', {})[
                'MDXC Roformer Model: MelBand Roformer | Big Beta 7 by unwa'
            ] = {
                'filename': BIG_BETA7_MODEL_FILENAME,
                'scores': {},
                'stems': ['vocals', 'other'],
                'target_stem': 'vocals',
                'download_files': [BIG_BETA7_MODEL_FILENAME, BIG_BETA7_CONFIG_FILENAME],
            }
            return supported_model_files

    return LocalModelSeparator


def _require_mdxc_model(separator: Separator) -> MDXCSeparator:
    """
    読み込み済みの分離器が MDXC モデルを保持していることを確認する。

    Args:
        separator (Separator): モデルをロードした `Separator`

    Returns:
        MDXCSeparator: 実際にロードされている MDXC モデル

    Raises:
        RuntimeError: MDXC モデルがロードされていない場合
    """

    # audio-separator は読み込み時に onnxruntime を必須で import するため、_load_separator_class() で読み込み済みのモジュールを参照する
    from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator

    model_instance = separator.model_instance
    if model_instance is None or not isinstance(model_instance, MDXCSeparator):
        raise RuntimeError('A Mel-Band Roformer model is required.')
    return model_instance


class RoformerSeparator:
    """
    Big Beta 7 または Bleed Suppressor をロードし、複数の音声ファイルへ再利用する。

    出力は `audio-separator` の既存の正規化設定を使った 44.1kHz・ステレオの float32 WAV とし、
    分離モデルが作るステムのうち、モードに対応する1つだけを保存する。
    """

    def __init__(
        self,
        mode: Literal['separate', 'denoise'],
        output_dir: Path,
        *,
        cache_dir: str | Path | None = None,
        on_progress_detail: DetailedProgressCallback | None = None,
    ) -> None:
        """
        指定されたモードのモデルをロードする。

        Args:
            mode (Literal['separate', 'denoise']): Big Beta 7 または Bleed Suppressor の選択
            output_dir (Path): モデルが作る一時音声の保存先
            cache_dir (str | Path | None): モデルの重みを保存するキャッシュフォルダ (省略時は環境変数または既定値を使う)
            on_progress_detail (DetailedProgressCallback | None): モデルのロードと推論の完了数を受け取る通知先

        Raises:
            RuntimeError: 指定したモデルを MDXC モデルとして確認できない場合
        """

        # 次の入力でも同じモデルを使うか、上位の分離処理が判断するための方式
        self.mode: RoformerMode = mode
        self._on_progress_detail = on_progress_detail
        # モデルの取得元と出力ステムを、初期化と separate_file() で共有する
        self._config = ROFORMER_MODE_CONFIGS[mode]
        # モデルの重みの取得先と読み込み先を同じキャッシュフォルダにそろえる
        self._cache_dir = resolve_cache_dir(cache_dir)
        # 推論中の入力変換と生成音声を置き、separate_file() の終了時に回収する
        self.output_dir = output_dir
        # 入力ごとの separate_file() で使い、release() で参照を外す分離器
        self.separator: Separator | None = None
        # モデル固有の設定へアクセスする処理は、ロード済み型を確認した後のメソッドだけで使う
        self._model: MDXCSeparator | None = None
        # 1回の分離で作る入力変換用一時ディレクトリを保持し、短尺パディングの保存先にも使う
        self._temporary_input_dir: Path | None = None

        report_progress(on_progress_detail, ProgressUpdate(mode, detail='Prepare model files'))
        self._prepare_local_model_files()
        separator_class = _load_separator_class()
        # audio-separator は自分のロガーにハンドラがなければ標準エラーへの出力を付けるので、先に空のハンドラを置いて防ぐ
        ## ログは audio_separator ロガーへ流れるだけになり、表示するかどうかは利用側が決める
        if not logging.getLogger('audio_separator').hasHandlers():
            logging.getLogger('audio_separator').addHandler(logging.NullHandler())
        # MPS ではチャンクを短くして注意機構の作業領域を抑える。チャンク長は各工程のチャンク計算でも同じ値を使う
        self._segment_size: int | None = MPS_SEGMENT_SIZE if _uses_mps() else None
        mdxc_params = dict(inspect.signature(separator_class.__init__).parameters['mdxc_params'].default)
        if self._segment_size is not None:
            mdxc_params.update(segment_size=self._segment_size, override_model_segment_size=True)
        # モデルのサンプルレートと音量補正をそろえ、後段では同じ振幅のまま保存する
        ## audio-separator は環境変数 AUDIO_SEPARATOR_MODEL_DIR があると model_file_dir 引数を無視するため、初期化の間だけ一時退避する
        with _without_audio_separator_model_dir_env():
            separator = separator_class(
                model_file_dir=str(self._cache_dir),
                output_dir=str(output_dir),
                output_format='WAV',
                normalization_threshold=NORMALIZATION_THRESHOLD,
                amplification_threshold=AMPLIFICATION_THRESHOLD,
                output_single_stem=self._config.output_stem,
                sample_rate=OUTPUT_SAMPLE_RATE,
                use_soundfile=True,
                mdxc_params=mdxc_params,
                # 工程ごとの INFO ログは量が多いので、警告以上だけを audio_separator ロガーへ流す
                log_level=logging.WARNING,
            )
        report_progress(on_progress_detail, ProgressUpdate(mode, detail='Load model'))
        # audio-separator はモデルの読み込みに失敗すると理由をログに書いて sys.exit(1) するので、
        ## ログを捕まえて理由を持った例外に変え、GPU メモリ不足の退避と再試行や利用側の後始末ができるようにする
        captured: list[str] = []

        class _CaptureErrors(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                captured.append(record.getMessage())

        capture = _CaptureErrors(level=logging.ERROR)
        logging.getLogger('audio_separator').addHandler(capture)
        try:
            separator.load_model(model_filename=self._config.model_name)
        except SystemExit as exception:
            reason = ' '.join(captured) or 'audio-separator exited while loading the model.'
            raise RuntimeError(f'Failed to load the {self._config.model_name} model: {reason}') from exception
        finally:
            logging.getLogger('audio_separator').removeHandler(capture)
        self.separator = separator
        self._model = _require_mdxc_model(separator)
        self._install_progress_callback()
        self._reduce_target_roformer_memory()
        self._preferred_device = str(self._active_model().torch_device)

    @property
    def model_name(self) -> str:
        """
        現在のモードで使うモデルファイル名を返す。

        Returns:
            str: モデルファイル名
        """

        return self._config.model_name

    def separate_file(self, source_path: Path, target_path: Path) -> None:
        """
        1つの音声からモードに対応するステムを取り出し、指定先へ保存する。

        Args:
            source_path (Path): 分離対象の音声ファイル
            target_path (Path): 44.1kHz・ステレオの float32 WAV を保存する先

        Raises:
            RuntimeError: モデルが解放済み、出力が生成されない、または出力形式が不正な場合
            ValueError: 入力と出力が同じファイルの場合
        """

        separator = self.separator
        if separator is None:
            raise RuntimeError('The Roformer separator has been released.')
        if source_path.resolve() == target_path.resolve():
            raise ValueError('The output path must differ from the input path.')

        self.output_dir.mkdir(parents=True, exist_ok=True)
        generated_path: Path | None = None
        with TemporaryDirectory(prefix='.roformer-input-', dir=self.output_dir) as temporary_dir:
            self._temporary_input_dir = Path(temporary_dir)
            try:
                prepared_source = self._prepare_model_input(source_path)
                input_scale = self._input_scale(prepared_source)
                scaled_source = self._scale_input(prepared_source, input_scale)
                model_input_path = self._prepare_short_input(scaled_source)
                output_name = f'{target_path.stem}-{self.mode}'
                generated_path = self._separate_segments(model_input_path, output_name)
                self._publish_output(generated_path, prepared_source, target_path, input_scale)
            finally:
                self._temporary_input_dir = None
                # 分離器の一時出力だけを回収し、完成した音声は指定の保存先に残す
                if (
                    generated_path is not None
                    and generated_path.resolve() != target_path.resolve()
                    and generated_path.is_file() is True
                ):
                    generated_path.unlink()

    def _separate_segments(self, source_path: Path, output_name: str) -> Path:
        """
        長い入力を区画ごとに推論し、余白をクロスフェードでつないだ1本の出力を返す。

        区画の境界はモデルのチャンク間隔の倍数に置き、各区画の前後にチャンク2つ分の余白を付けます。
        これで区画の内側ではモデルが一括推論と同じ位置のチャンクを見るため、つなぎ目以外は同じ出力になります。
        つなぎ目はチャンク間隔1つ分の幅で、前の区画から次の区画へ直線的に混ぜます。

        Args:
            source_path (Path): float32・2チャンネル以下にそろえたモデル入力
            output_name (str): audio-separator に渡す出力名

        Returns:
            Path: モデルの出力 (44.1kHz の WAV)。呼び出し元が回収する
        """

        source_info = sf.info(source_path)
        segment_frames = SEGMENT_SECONDS * OUTPUT_SAMPLE_RATE
        frames = round(source_info.frames * OUTPUT_SAMPLE_RATE / source_info.samplerate)
        # 端数の区画が短くなりすぎないよう、区画数を丸めてから境界を決める
        segment_count = max(1, round(frames / segment_frames))
        if segment_count == 1:
            return self._run_separator(source_path, output_name, 0, None)
        temporary_input_dir = self._temporary_input_dir or self.output_dir
        if source_info.samplerate != OUTPUT_SAMPLE_RATE:
            # 境界をチャンク間隔に合わせるため、audio-separator と同じ soxr で先に 44.1kHz へそろえる
            ## 長さは出力の配置で使う丸めと同じ frames にそろえ、区画の境界の計算と後段の検査が同じ長さを見るようにする
            resampled_path = temporary_input_dir / 'resampled-input.wav'
            _resample_file(source_path, resampled_path, OUTPUT_SAMPLE_RATE, frames)
            source_path = resampled_path
        model = self._active_model()
        hop_length, dimension = self._timing_config()
        chunk_size = hop_length * (dimension - 1)
        # audio-separator 0.46 以降は overlap を「重なる窓の数」として間隔をチャンクの等分にし、
        ## それより前は overlap を秒として間隔にする (2秒)。区画の境界とつなぎ目の幅は、使われる方の間隔にそろえる
        is_legacy_schedule = not hasattr(model, '_roformer_chunk_starts')
        legacy_step = min(int(model.overlap * OUTPUT_SAMPLE_RATE), chunk_size)
        step = legacy_step if is_legacy_schedule else chunk_size // model.overlap
        # 区画の先頭ではチャンク1つ分、末尾では末尾専用のチャンクが加わる分だけ出力が変わるため、余白はチャンク2つ分にする
        margin = 2 * chunk_size
        crossfade = step
        boundaries = [round(index * frames / segment_count / step) * step for index in range(segment_count)]
        boundaries.append(frames)
        segments = [(max(0, start - margin), min(frames, stop + margin)) for start, stop in pairwise(boundaries)]
        chunk_counts = [
            -(-(stop - start) // step) if is_legacy_schedule else _count_chunks(stop - start, chunk_size, step)
            for start, stop in segments
        ]
        total_chunks = sum(chunk_counts)
        merged_path = self.output_dir / f'{output_name}-merged.wav'
        segment_path = temporary_input_dir / 'segment.wav'
        merged: sf.SoundFile | None = None
        # 前の区画のつなぎ目の波形を保持し、次の区画の同じ位置と直線的に混ぜる
        pending: np.ndarray | None = None
        completed_chunks = 0
        try:
            for index, (segment_start, segment_stop) in enumerate(segments):
                _copy_range(source_path, segment_path, segment_start, segment_stop)
                generated_path = self._run_separator(segment_path, output_name, completed_chunks, total_chunks)
                completed_chunks += chunk_counts[index]
                try:
                    with sf.SoundFile(generated_path) as generated:
                        if merged is None:
                            merged = sf.SoundFile(
                                merged_path,
                                mode='w',
                                samplerate=OUTPUT_SAMPLE_RATE,
                                channels=generated.channels,
                                format='WAV',
                                subtype='FLOAT',
                            )
                        is_last = index == len(segments) - 1
                        # 区画の出力の先頭は segment_start に対応する。前後の余白のうち、つなぎ目だけを混合に使う
                        first_kept = 0 if index == 0 else boundaries[index] - crossfade - segment_start
                        last_kept = generated.frames if is_last else boundaries[index + 1] + crossfade - segment_start
                        if generated.frames < last_kept:
                            raise RuntimeError(f'Roformer output is shorter than the segment. source: {source_path}')
                        generated.seek(first_kept)
                        cursor = first_kept
                        if pending is not None:
                            head = generated.read(len(pending), dtype='float32', always_2d=True)
                            ramp = np.linspace(0, 1, len(pending), endpoint=False, dtype=np.float32)[:, None]
                            merged.write(np.asarray(pending * (1 - ramp) + head * ramp, dtype=np.float32))
                            cursor += len(head)
                        keep_stop = last_kept if is_last else last_kept - 2 * crossfade
                        while cursor < keep_stop:
                            chunk = generated.read(
                                min(keep_stop - cursor, OUTPUT_SAMPLE_RATE * 30), dtype='float32', always_2d=True
                            )
                            if len(chunk) == 0:
                                break
                            merged.write(chunk)
                            cursor += len(chunk)
                        pending = None if is_last else generated.read(2 * crossfade, dtype='float32', always_2d=True)
                finally:
                    generated_path.unlink(missing_ok=True)
        finally:
            if merged is not None:
                merged.close()
            segment_path.unlink(missing_ok=True)
        return merged_path

    def _run_separator(
        self, source_path: Path, output_name: str, completed_chunks: int, total_chunks: int | None
    ) -> Path:
        """
        audio-separator に1回の推論を任せ、生成された WAV の場所を返す。

        Args:
            source_path (Path): モデルへ渡す音声
            output_name (str): audio-separator に渡す出力名
            completed_chunks (int): 分割推論で先に完了したチャンク数 (通知の下駄)
            total_chunks (int | None): 分割推論の全チャンク数 (1回で推論する場合は None)

        Returns:
            Path: 生成された WAV
        """

        separator = self.separator
        if separator is None:
            raise RuntimeError('The Roformer separator has been released.')
        # 通知先をこの呼び出しへ結び付け、別の分離器の tqdm は元の動作を保つ
        token = _MODEL_PROGRESS.set(
            (
                self.mode,
                self._on_progress_detail,
                str(self._active_model().torch_device),
                completed_chunks,
                total_chunks,
            )
        )
        try:
            output_files = separator.separate(
                str(source_path),
                custom_output_names={self._config.output_stem: output_name},
            )
        finally:
            _MODEL_PROGRESS.reset(token)
        if len(output_files) == 0:
            raise RuntimeError(f'Roformer produced no output. source: {source_path}')
        generated_path = Path(output_files[0])
        if generated_path.is_file() is False:
            generated_path = self.output_dir / generated_path
        if generated_path.is_file() is False:
            generated_path = self.output_dir / f'{output_name}.wav'
        if generated_path.is_file() is False:
            raise RuntimeError(f'Roformer output was not found. source: {source_path}')
        return generated_path

    def _timing_config(self) -> tuple[int, int]:
        """
        モデルの STFT 間隔とチャンクのフレーム数を設定から取り出す。

        Returns:
            tuple[int, int]: STFT の間隔と、1チャンクのフレーム数 (dim_t)
        """

        model = self._active_model()
        model_data = model.model_data
        if not isinstance(model_data, dict):
            raise RuntimeError('The Roformer model configuration is unavailable.')
        model_config = model_data.get('model')
        audio_config = model_data.get('audio')
        inference_config = model_data.get('inference')
        if (
            not isinstance(model_config, dict)
            or not isinstance(audio_config, dict)
            or not isinstance(inference_config, dict)
        ):
            raise RuntimeError('The Roformer timing configuration is unavailable.')
        hop_length = model_config.get('stft_hop_length') or audio_config.get('hop_length')
        dimension = self._segment_size if self._segment_size is not None else inference_config.get('dim_t')
        if not isinstance(hop_length, int) or not isinstance(dimension, int):
            raise RuntimeError('The Roformer timing configuration is invalid.')
        return hop_length, dimension

    def release(self) -> None:
        """
        モデル参照を外し、呼び出し側が推論用メモリを解放できる状態にする。
        """

        self._model = None
        self.separator = None
        gc.collect()
        if torch.cuda.is_available() is True:
            torch.cuda.empty_cache()

    def move_to(self, device: str) -> None:
        """
        モデル本体と分離器の転送先を同時に切り替える。

        Args:
            device (str): PyTorch が解釈できる転送先デバイス
        """

        model = self._active_model()
        target = torch.device(device)
        model_run = model.model_run
        if model_run is None:
            raise RuntimeError('The Roformer model has not been loaded.')
        model_run.to(target)
        model.torch_device = target
        if self.separator is not None:
            self.separator.torch_device = target

    def restore_device(self) -> None:
        """待機中に CPU へ退避したモデルを通常の転送先へ戻す。"""

        self.move_to(self._preferred_device)

    @staticmethod
    @cache
    def _install_progress_callback() -> None:
        """既存の推論ループから、チャンクの計算完了を取り出す。"""

        # audio-separator は読み込み時に onnxruntime を必須で import するため、_load_separator_class() で読み込み済みのモジュールを参照する
        from audio_separator.separator.architectures import mdxc_separator

        original_tqdm = mdxc_separator.tqdm

        def track_chunks(items: Iterable[Any], *args: Any, **kwargs: Any) -> Iterator[Any]:
            """
            上流の各反復が終わった後に、実際に完了したチャンク数を通知する。

            Args:
                items (Iterable[Any]): 上流が推論するチャンクの列
                *args (Any): 上流の tqdm に渡す位置引数
                **kwargs (Any): 上流の tqdm に渡すキーワード引数

            Yields:
                Any: 上流が次に推論するチャンク
            """

            # Voisolate の呼び出しだけ通知を取り出し、同じプロセスの別用途は上流へ戻す
            context = _MODEL_PROGRESS.get()
            if context is None:
                yield from original_tqdm(items, *args, **kwargs)
                return
            stage, callback, device, offset, grand_total = context
            if callback is None:
                yield from items
                return
            # ループ本体が終了してから数えることで、投入予定数と完了数を区別する
            ## 分割推論では、先に完了した区画のチャンク数を足して全体の進捗として通知する
            total = grand_total if grand_total is not None else (len(items) if isinstance(items, Sized) else None)
            completed = offset
            pending: deque[torch.cuda.Event] = deque()
            report_progress(callback, ProgressUpdate(stage, completed, total, 'chunks', detail='Model inference'))
            for item in items:
                yield item
                # CUDA は計算の投入と完了が異なるため、同じストリームの完了イベントを確認する
                ## 各チャンクで強制同期せず、推論と進捗確認を並行して進める
                if device.startswith('cuda'):
                    event = torch.cuda.Event()
                    event.record(torch.cuda.current_stream(device))
                    pending.append(event)
                    while pending and pending[0].query():
                        pending.popleft()
                        completed += 1
                else:
                    completed += 1
                report_progress(callback, ProgressUpdate(stage, completed, total, 'chunks', detail='Model inference'))
            # 最後に投入した計算も、完了した順に通知してから出力の後処理へ進む
            while pending:
                if pending[0].query():
                    pending.popleft()
                    completed += 1
                    report_progress(
                        callback, ProgressUpdate(stage, completed, total, 'chunks', detail='Model inference')
                    )
                else:
                    time.sleep(0.05)

        mdxc_separator.tqdm = track_chunks

    def _prepare_local_model_files(self) -> None:
        """Big Beta 7 の本体と設定をキャッシュフォルダへ直接配置する。"""

        if len(self._config.hugging_face_files) == 0:
            return
        repository = self._config.hugging_face_repo_id
        if repository is None:
            raise RuntimeError('A Hugging Face repository is required for this model.')

        self._cache_dir.mkdir(parents=True, exist_ok=True)
        missing_files = [
            (source_filename, self._cache_dir / local_filename)
            for source_filename, local_filename in self._config.hugging_face_files
            if (self._cache_dir / local_filename).is_file() is False
        ]
        if len(missing_files) == 0:
            return
        # local_dir をキャッシュフォルダ内の一時領域へ向けて取得し、完了後に同一ファイルシステム上でリネームする
        ## Hugging Face の共有キャッシュへ二重保存せず、取得途中の不完全なファイルや補助メタデータも終了時に片付ける
        ## 複数プロセスが同じ空キャッシュへ同時起動した際の重複ダウンロードを防ぐため、ファイル単位の待機ロック後に存在を再確認する
        for source_filename, target_path in missing_files:
            lock_path = self._cache_dir / f'.{target_path.name}.lock'
            with _cache_file_lock(lock_path):
                if target_path.is_file() is True:
                    continue
                with TemporaryDirectory(prefix='.voisolate-download-', dir=self._cache_dir) as download_dir:
                    downloaded_path = Path(
                        hf_hub_download(repo_id=repository, filename=source_filename, local_dir=download_dir)
                    )
                    downloaded_path.replace(target_path)

    @staticmethod
    def _input_scale(source_path: Path) -> float:
        """モデルの正規化しきい値へ合わせる入力倍率を求める。"""

        peak = 0.0
        with sf.SoundFile(source_path) as source:
            while True:
                chunk = source.read(44100 * 30, dtype='float32', always_2d=True)
                if len(chunk) == 0:
                    break
                peak = max(peak, float(np.max(np.abs(chunk))))
        return NORMALIZATION_THRESHOLD / peak if peak > NORMALIZATION_THRESHOLD else 1.0

    def _scale_input(self, source_path: Path, scale: float) -> Path:
        """入力ピークが高い場合だけ一時 WAV へ縮小する。"""

        if scale == 1.0:
            return source_path
        temporary_input_dir = self._temporary_input_dir or self.output_dir
        temporary_input_dir.mkdir(parents=True, exist_ok=True)
        scaled_path = temporary_input_dir / 'scaled-input.wav'
        with (
            sf.SoundFile(source_path) as source,
            sf.SoundFile(
                scaled_path,
                mode='w',
                samplerate=source.samplerate,
                channels=source.channels,
                format='WAV',
                subtype='FLOAT',
            ) as target,
        ):
            while True:
                chunk = source.read(44100 * 30, dtype='float32', always_2d=True)
                if len(chunk) == 0:
                    break
                target.write(np.asarray(chunk * np.float32(scale), dtype=np.float32))
        return scaled_path

    def _prepare_model_input(self, source_path: Path) -> Path:
        """
        `audio-separator` へ渡す入力を float32 WAV と2チャンネル以下へそろえる。

        Args:
            source_path (Path): 分離対象の音声ファイル

        Returns:
            Path: 元ファイル、または変換した一時 WAV

        Raises:
            RuntimeError: 入力を PyAV または SoundFile でデコードできない場合
        """

        try:
            source_info = sf.info(source_path)
        except (OSError, RuntimeError, sf.LibsndfileError):
            source_info = None
        if source_info is not None and source_info.subtype == 'FLOAT' and source_info.channels <= 2:
            return source_path

        temporary_input_dir = self._temporary_input_dir or self.output_dir
        temporary_input_dir.mkdir(parents=True, exist_ok=True)
        converted_path = temporary_input_dir / 'input.wav'
        try:
            if source_info is not None and source_info.channels <= 2:
                with (
                    AudioSource(source_path) as source,
                    sf.SoundFile(
                        converted_path,
                        mode='w',
                        samplerate=source.sample_rate,
                        channels=source.channels,
                        format='WAV',
                        subtype='FLOAT',
                    ) as target,
                ):
                    for first in range(0, source.frames, source.sample_rate * 30):
                        target.write(source.read(first, min(source.frames, first + source.sample_rate * 30)))
            else:
                # チャンネル配置を解釈できる PyAV に、多チャンネルの標準ステレオ化も任せる
                with av.open(str(source_path), mode='r') as container:
                    stream = container.streams.audio[0]
                    sample_rate = stream.codec_context.sample_rate
                    if sample_rate is None:
                        raise ValueError('Audio does not provide a sample rate.')
                    resampler = av.AudioResampler(format='fltp', layout='stereo', rate=sample_rate)
                    with sf.SoundFile(
                        converted_path,
                        mode='w',
                        samplerate=sample_rate,
                        channels=2,
                        format='WAV',
                        subtype='FLOAT',
                    ) as target:
                        for decoded in container.decode(stream):
                            for frame in resampler.resample(decoded):
                                target.write(np.asarray(frame.to_ndarray().T, dtype=np.float32))
                        for frame in resampler.resample(None):
                            target.write(np.asarray(frame.to_ndarray().T, dtype=np.float32))
        except (OSError, ValueError, av.FFmpegError, sf.LibsndfileError) as exception:
            raise RuntimeError(f'Failed to prepare audio input: {source_path}') from exception
        return converted_path

    def _reduce_target_roformer_memory(self) -> None:
        """単一ステムの長尺推論で、保存するステムだけに全長バッファを割り当てる。"""

        model = self._active_model()
        model_data = model.model_data
        if not isinstance(model_data, dict):
            raise RuntimeError('The Roformer model configuration is unavailable.')
        training_config = model_data.get('training')
        if not isinstance(training_config, dict):
            raise RuntimeError('The Roformer training configuration is unavailable.')
        target_instrument = training_config.get('target_instrument')
        instruments = training_config.get('instruments')
        if target_instrument is not None and isinstance(instruments, list) and instruments != [target_instrument]:
            # MDXCSeparator は設定を ml_collections.ConfigDict へ変換して保持するため、実際の型を確認してから書き換える
            runtime_training_config = model.model_data_cfgdict.get('training')
            if not isinstance(runtime_training_config, ConfigDict):
                raise RuntimeError('The Roformer runtime training configuration is unavailable.')
            runtime_training_config['instruments'] = [target_instrument]
        if (
            isinstance(model.primary_stem_name, str)
            and self._config.output_stem.casefold() == model.primary_stem_name.casefold()
        ):
            model.is_primary_stem_main_target = False

    def _active_model(self) -> MDXCSeparator:
        """
        解放されていない MDXC モデルを返す。

        Returns:
            MDXCSeparator: 現在ロードされている MDXC モデル

        Raises:
            RuntimeError: モデルが解放済みの場合
        """

        model = self._model
        if model is None:
            raise RuntimeError('The Roformer separator has been released.')
        return model

    def _prepare_short_input(self, source_path: Path) -> Path:
        """
        モデルの1チャンクより短い入力だけ、float32 の無音を足した WAV へ変換する。

        Args:
            source_path (Path): 分離対象の音声ファイル

        Returns:
            Path: モデルへ渡す元音声、または無音を追加した一時 WAV
        """

        hop_length, dimension = self._timing_config()
        minimum_samples = hop_length * (dimension - 1)

        # ヘッダだけを先に読み、必要な入力だけを float32 で読み込む
        source_info = sf.info(source_path)
        estimated_samples = round(source_info.frames * OUTPUT_SAMPLE_RATE / source_info.samplerate)
        if estimated_samples >= minimum_samples:
            return source_path

        required_source_samples = int(np.ceil(minimum_samples * source_info.samplerate / OUTPUT_SAMPLE_RATE))
        audio, source_sample_rate = sf.read(source_path, dtype='float32', always_2d=True)
        padded_audio = np.pad(audio, ((0, max(0, required_source_samples - len(audio))), (0, 0)))
        padding_directory = self._temporary_input_dir or self.output_dir
        padding_directory.mkdir(parents=True, exist_ok=True)
        padded_path = padding_directory / f'{source_path.stem}-padded.wav'
        sf.write(padded_path, padded_audio, source_sample_rate, format='WAV', subtype='FLOAT')
        return padded_path

    def _publish_output(
        self, generated_path: Path, source_path: Path, target_path: Path, input_scale: float = 1.0
    ) -> None:
        """
        分離結果をステレオ・44.1kHz・float32 へそろえ、元の再生時間へ切り詰めて保存する。

        Args:
            generated_path (Path): `audio-separator` が生成したステム
            source_path (Path): 元音声の長さを確認する入力
            target_path (Path): 完成した WAV の保存先

        Raises:
            RuntimeError: 生成結果のレートまたはチャンネル数が対応範囲外の場合
        """

        source_info = sf.info(source_path)
        generated_info = sf.info(generated_path)
        if generated_info.samplerate != OUTPUT_SAMPLE_RATE:
            raise RuntimeError(f'Roformer output has an unexpected sample rate: {generated_info.samplerate}')
        if generated_info.frames == 0:
            raise RuntimeError(f'Roformer output is empty. source: {source_path}')
        if generated_info.channels not in (1, 2):
            raise RuntimeError(f'Roformer output has an unsupported channel count: {generated_info.channels}')

        expected_frames = round(source_info.frames * OUTPUT_SAMPLE_RATE / source_info.samplerate)
        if generated_info.frames < expected_frames:
            raise RuntimeError(f'Roformer output is shorter than the input. source: {source_path}')

        target_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.roformer-output-', dir=target_path.parent) as temporary_dir:
            temporary_path = Path(temporary_dir) / target_path.name
            # 分割して読み書きし、長尺の出力をもう一度全長の配列へ読み込むメモリを省く
            with (
                sf.SoundFile(generated_path) as source,
                sf.SoundFile(
                    temporary_path,
                    mode='w',
                    samplerate=OUTPUT_SAMPLE_RATE,
                    channels=2,
                    format='WAV',
                    subtype='FLOAT',
                ) as output,
            ):
                remaining = expected_frames
                report_progress(
                    self._on_progress_detail,
                    ProgressUpdate(self.mode, 0, expected_frames, 'samples', 'Restore output level'),
                )
                while remaining > 0:
                    audio = source.read(min(remaining, OUTPUT_SAMPLE_RATE * 30), dtype='float32', always_2d=True)
                    if generated_info.channels == 1:
                        audio = np.repeat(audio, 2, axis=1)
                    output.write(np.asarray(audio / np.float32(input_scale), dtype=np.float32))
                    remaining -= len(audio)
                    report_progress(
                        self._on_progress_detail,
                        ProgressUpdate(
                            self.mode, expected_frames - remaining, expected_frames, 'samples', 'Restore output level'
                        ),
                    )
            temporary_path.replace(target_path)
        report_progress(
            self._on_progress_detail,
            ProgressUpdate(
                self.mode, expected_frames, expected_frames, 'samples', 'Restore output level', status='completed'
            ),
        )

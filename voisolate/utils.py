"""Voisolate のパス解決、FLAC タグ、音声 I/O、作業フォルダ管理のユーティリティ。"""

from __future__ import annotations

import json
import shutil
import sys
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import IO, Any

import numpy as np
import soundfile as sf
import soxr
from mutagen.flac import FLAC

from voisolate import VERSION
from voisolate.audio import Audio, AudioOutput, AudioSource
from voisolate.progress import DetailedProgressCallback, ProgressStage, ProgressUpdate, report_progress


def output_path_for(
    input_path: str | Path,
    mode: StrEnum | str,
    stem: StrEnum | str = 'vocals',
    output_dir: str | Path | None = None,
) -> Path:
    """
    入力名と処理方式から仕様に沿った FLAC 保存先を返す。

    Args:
        input_path (str | Path): 処理対象の音声ファイル
        mode (StrEnum | str): 声の抽出に使う処理方式
        stem (StrEnum | str): 保存する音声の種類
        output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)

    Returns:
        Path: モードと音声の種類を含む FLAC の保存先
    """

    source = Path(input_path)
    mode_value = mode.value if isinstance(mode, StrEnum) else str(mode)
    stem_value = stem.value if isinstance(stem, StrEnum) else str(stem)
    suffix = '-inst' if stem_value == 'inst' else ''
    if mode_value == 'subtract':
        suffix = ''
    directory = Path(output_dir) if output_dir is not None else source.parent
    return directory / f'{source.stem}.voisolate-{mode_value}{suffix}.flac'


def work_directory_for(
    input_path: str | Path, mode: StrEnum | str, output_dir: str | Path | None = None
) -> Path:
    """
    入力ごとに各工程の音声を置く作業フォルダを返す。

    処理が途中で止まっても完成した工程の音声はここに残り、同じ条件の再実行でそのまま使われます。
    最終出力の保存が終わると、このフォルダは削除されます。

    Args:
        input_path (str | Path): 処理対象の音声ファイル
        mode (StrEnum | str): 声の抽出に使う処理方式
        output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)

    Returns:
        Path: 出力先フォルダ内の隠しフォルダ
    """

    mode_value = mode.value if isinstance(mode, StrEnum) else str(mode)
    output_path = output_path_for(input_path, mode_value, 'vocals', output_dir)
    return output_path.parent / f'.{Path(input_path).stem}.voisolate-{mode_value}.work'


def read_voisolate_tags(path: str | Path) -> dict[str, str]:
    """
    FLAC の Voisolate 専用タグを読み取る。

    Args:
        path (str | Path): タグを読み取る音声ファイル

    Returns:
        dict[str, str]: 見つかった Voisolate 専用タグ (読み取れない場合は空の辞書)
    """

    try:
        audio = FLAC(str(path))
    except Exception:
        return {}
    return {
        key: str(audio[key][0])
        for key in ('VOISOLATE_VERSION', 'VOISOLATE_MODE', 'VOISOLATE_STEM', 'VOISOLATE_REFERENCE')
        if key in audio and len(audio[key]) > 0
    }


def is_processed_audio(path: str | Path) -> bool:
    """
    名前または専用タグから Voisolate の生成物か判定する。

    Args:
        path (str | Path): 判定する音声ファイル

    Returns:
        bool: Voisolate の生成物と判定した場合は True
    """

    candidate = Path(path)
    if '.voisolate-' in candidate.name:
        return True
    return 'VOISOLATE_MODE' in read_voisolate_tags(candidate)


def read_audio(
    path: Path,
    *,
    on_progress_detail: DetailedProgressCallback | None = None,
    stage: ProgressStage = 'decode',
) -> tuple[Audio, int]:
    """
    float32 のまま音声を読み、完了したサンプル数を通知する。

    Args:
        path (Path): 読み出す音声ファイル
        on_progress_detail (DetailedProgressCallback | None): 読み出し済みサンプル数の通知先
        stage (ProgressStage): この読み出しを含む工程

    Returns:
        tuple[Audio, int]: float32 波形とサンプルレート
    """

    # 入力形式を限定せず、libsndfile で読めない音声も AudioSource の PyAV デコードへ渡す
    with AudioSource(path) as source:
        audio = np.empty((source.frames, source.channels), dtype=np.float32)
        report_progress(on_progress_detail, ProgressUpdate(stage, 0, source.frames, 'samples', 'Read audio', path.name))
        for first in range(0, source.frames, source.sample_rate * 5):
            stop = min(source.frames, first + source.sample_rate * 5)
            audio[first:stop] = source.read(first, stop)
            report_progress(
                on_progress_detail, ProgressUpdate(stage, stop, source.frames, 'samples', 'Read audio', path.name)
            )
        report_progress(
            on_progress_detail,
            ProgressUpdate(stage, source.frames, source.frames, 'samples', 'Read audio', path.name, 'completed'),
        )
        return audio, source.sample_rate


def write_flac(
    path: Path,
    source: AudioSource,
    mode: StrEnum | str,
    stem: str,
    reference: str,
    *,
    on_progress_detail: DetailedProgressCallback | None = None,
) -> float:
    """
    波形をピーク処理し、完成した 24-bit FLAC とタグを保存先へ配置する。

    音声全体を読み込まず、ピークの確認と書き込みの2回に分けて区間ごとに読みます。

    Args:
        path (Path): 完成音声の保存先
        source (AudioSource): 保存する float32 波形 (ファイルまたは配列)
        mode (StrEnum | str): 専用タグに記録する処理モード
        stem (str): 専用タグに記録する音声の種類
        reference (str): 参照減算を適用した場合は applied、それ以外は none
        on_progress_detail (DetailedProgressCallback | None): 保存済みサンプル数と配置完了の通知先

    Returns:
        float: 保存時の音量調整を適用した波形のピーク
    """

    mode_value = mode.value if isinstance(mode, StrEnum) else str(mode)
    frames = source.frames
    block = source.sample_rate * 5
    peak = 0.0
    for first in range(0, frames, block):
        chunk = source.read(first, min(frames, first + block))
        peak = max(peak, float(np.max(np.abs(chunk))) if chunk.size else 0.0)
    scale = np.float32(1.0 / peak if peak > 1.0 else 1.0)
    stored_peak = 0.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.voisolate-', dir=path.parent) as temporary:
        temporary_path = Path(temporary) / path.name
        report_progress(on_progress_detail, ProgressUpdate('save', 0, frames, 'samples', 'Write FLAC', path.name))
        # 量子化と音量調整は全体で共通とし、書き込みだけを分けて実際の保存量を通知する
        with sf.SoundFile(
            temporary_path,
            'w',
            samplerate=source.sample_rate,
            channels=source.channels,
            format='FLAC',
            subtype='PCM_24',
        ) as output:
            for first in range(0, frames, block):
                stop = min(frames, first + block)
                chunk = source.read(first, stop)
                if scale != 1.0:
                    chunk = np.asarray(chunk * scale, dtype=np.float32)
                stored_peak = max(stored_peak, float(np.max(np.abs(chunk))) if chunk.size else 0.0)
                output.write(chunk)
                report_progress(
                    on_progress_detail, ProgressUpdate('save', stop, frames, 'samples', 'Write FLAC', path.name)
                )
        tags = FLAC(str(temporary_path))
        tags['VOISOLATE_VERSION'] = VERSION
        tags['VOISOLATE_MODE'] = mode_value
        tags['VOISOLATE_STEM'] = stem
        tags['VOISOLATE_REFERENCE'] = reference
        tags.save()
        AudioOutput.publish(temporary_path, path, overwrite=True)
    report_progress(
        on_progress_detail,
        ProgressUpdate('save', frames, frames, 'samples', 'Write FLAC', str(path), 'completed'),
    )
    return stored_peak


def resample_to_wav(
    source_path: Path,
    target_path: Path,
    sample_rate: int,
    channels: int,
    frames: int,
    *,
    on_progress_detail: DetailedProgressCallback | None = None,
    stage: ProgressStage = 'save',
    subtract_path: Path | None = None,
) -> None:
    """
    音声を区間ごとにリサンプルとチャンネル調整し、指定の長さへそろえた float32 WAV を保存する。

    Args:
        source_path (Path): 変換する音声
        target_path (Path): 保存先 (完成後にだけ配置する)
        sample_rate (int): 出力のサンプルレート
        channels (int): 出力のチャンネル数
        frames (int): 出力のサンプル数 (足りない分は無音で埋め、余る分は切り詰める)
        on_progress_detail (DetailedProgressCallback | None): 読み出し済みサンプル数の通知先
        stage (ProgressStage): この処理を含む工程
        subtract_path (Path | None): 出力と同じ形式の波形を、変換後の各区間から差し引く場合に指定する
    """

    from contextlib import nullcontext

    def _adjust_channels(audio: Audio, target_channels: int) -> Audio:
        if audio.shape[1] == 1 and target_channels == 2:
            return np.repeat(audio, 2, axis=1)
        if audio.shape[1] > target_channels:
            return audio[:, :target_channels]
        if audio.shape[1] < target_channels:
            return np.pad(audio, ((0, 0), (0, target_channels - audio.shape[1])))
        return audio

    temporary_path = target_path.with_name(f'{target_path.name}.part')
    with (
        AudioSource(source_path) as source,
        AudioSource(subtract_path) if subtract_path is not None else nullcontext(None) as subtrahend,
        sf.SoundFile(
            temporary_path, mode='w', samplerate=sample_rate, channels=channels, format='WAV', subtype='FLOAT'
        ) as target,
    ):
        resampler = (
            soxr.ResampleStream(source.sample_rate, sample_rate, source.channels, dtype='float32')
            if source.sample_rate != sample_rate
            else None
        )
        block = source.sample_rate * 5
        written = 0
        report_progress(
            on_progress_detail, ProgressUpdate(stage, 0, source.frames, 'samples', 'Read audio', source_path.name)
        )
        for first in range(0, source.frames, block):
            stop = min(source.frames, first + block)
            chunk = source.read(first, stop)
            if resampler is not None:
                chunk = np.asarray(resampler.resample_chunk(chunk, last=stop >= source.frames), dtype=np.float32)
            chunk = _adjust_channels(chunk, channels)
            chunk = chunk[: max(0, frames - written)]
            if subtrahend is not None and len(chunk) > 0:
                chunk = np.asarray(chunk - subtrahend.read(written, written + len(chunk)), dtype=np.float32)
            if len(chunk) > 0:
                target.write(chunk)
                written += len(chunk)
            report_progress(
                on_progress_detail,
                ProgressUpdate(stage, stop, source.frames, 'samples', 'Read audio', source_path.name),
            )
        # リサンプルで端数が減った分は、配列版と同じく末尾を無音で埋める
        while written < frames:
            stop = min(frames, written + block)
            chunk = np.zeros((stop - written, channels), dtype=np.float32)
            if subtrahend is not None:
                chunk -= subtrahend.read(written, stop)
            target.write(chunk)
            written = stop
        report_progress(
            on_progress_detail,
            ProgressUpdate(stage, source.frames, source.frames, 'samples', 'Read audio', source_path.name, 'completed'),
        )
    temporary_path.replace(target_path)


def write_instrumental_wav(
    input_path: Path,
    vocals_path: Path,
    sample_rate: int,
    target_path: Path,
    *,
    on_progress_detail: DetailedProgressCallback | None = None,
) -> None:
    """
    元音声から抽出した声を区間ごとに差し引き、インストの float32 WAV を保存する。

    Args:
        input_path (Path): 参照減算前の元音声
        vocals_path (Path): 抽出した声の float32 WAV
        sample_rate (int): 声の波形のサンプルレート
        target_path (Path): インストの保存先
        on_progress_detail (DetailedProgressCallback | None): 元音声の読み出し進捗の通知先
    """

    # 保存時の音量調整より前に、同じサンプル配置と音量スケールで差分を求める
    vocals_info = sf.info(vocals_path)
    resample_to_wav(
        input_path,
        target_path,
        sample_rate,
        vocals_info.channels,
        vocals_info.frames,
        on_progress_detail=on_progress_detail,
        subtract_path=vocals_path,
    )


def remove_stage_files(work: Path) -> None:
    """
    作業フォルダの中身をロックファイルだけ残して消す。

    Args:
        work (Path): ロック中の作業フォルダ
    """

    for child in work.iterdir():
        if child.name == 'lock':
            continue
        if child.is_dir():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


class WorkLock:
    """
    作業フォルダを使う間だけ OS のファイルロックを持ち、別プロセスの同じ入力の処理と衝突しないようにする。

    ロックはプロセスの終了で OS が解放するので、強制終了しても残ったロックが次の実行を妨げることはありません。
    """

    def __init__(self, work: Path) -> None:
        self._path = work / 'lock'
        self._file = self._path.open('a+')
        try:
            self._lock_file(self._file)
        except OSError:
            self._file.close()
            raise RuntimeError(f'Another process is already processing this input (work folder: {work}).') from None

    @staticmethod
    def _lock_file(file: IO[str]) -> None:
        """
        ファイルの先頭1バイトを、待たずに排他ロックする。

        Args:
            file (IO[str]): ロックするファイル
        """

        if sys.platform == 'win32':
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    @staticmethod
    def _unlock_file(file: IO[str]) -> None:
        """
        _lock_file() でロックしたファイルを解放する。

        Args:
            file (IO[str]): 解放するファイル
        """

        if sys.platform == 'win32':
            import msvcrt

            file.seek(0)
            msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(file.fileno(), fcntl.LOCK_UN)

    def release(self) -> None:
        """ロックを解放する。作業フォルダの削除はこの後に行う。"""

        if self._file.closed:
            return
        try:
            self._unlock_file(self._file)
        finally:
            self._file.close()


def file_signature(path: Path) -> list[Any]:
    """
    ファイルのパス・サイズ・更新時刻を条件比較用のリストとして返す。

    Args:
        path (Path): 対象ファイルのパス

    Returns:
        list[Any]: パス文字列、ファイルサイズ、更新時刻 (ナノ秒) のリスト
    """

    status = path.stat()
    return [str(path), status.st_size, status.st_mtime_ns]


def read_manifest(path: Path) -> dict[str, Any] | None:
    """
    作業フォルダのステージ条件記録 (stages.json) を読み取る。

    Args:
        path (Path): マニフェストファイルのパス

    Returns:
        dict[str, Any] | None: 読み取った辞書 (読めない場合や不正な形式の場合は None)
    """

    try:
        loaded = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    """
    ステージ条件記録 (stages.json) を一時ファイル経由で安全に書き込む。

    Args:
        path (Path): マニフェストファイルのパス
        manifest (dict[str, Any]): 保存する条件の辞書
    """

    temporary_path = path.with_name(f'{path.name}.part')
    temporary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary_path.replace(path)

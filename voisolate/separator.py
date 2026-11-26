"""参照減算と音源分離モデルを組み合わせる公開 API。"""

from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import IO, Any, Self

import numpy as np
import soundfile as sf
import soxr
from mutagen.flac import FLAC

from voisolate.audio import Audio, AudioOutput, AudioSource, ReferenceTracks
from voisolate.canceller import CancellationResult, Canceller
from voisolate.ensemble import combine_min_fft
from voisolate.progress import DetailedProgressCallback, ProgressStage, ProgressUpdate, report_progress
from voisolate.roformer import ROFORMER_MODE_CONFIGS, RoformerMode, RoformerSeparator


# 作業フォルダのロックに使うファイルロックは OS ごとに別のモジュールで提供されるため、ロックと解放を OS ごとに定義する
if sys.platform == 'win32':
    import msvcrt

    def _lock_file(file: IO[str]) -> None:
        """
        ファイルの先頭1バイトを、待たずに排他ロックする。

        Args:
            file (IO[str]): ロックするファイル
        """

        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock_file(file: IO[str]) -> None:
        """
        _lock_file() でロックしたファイルを解放する。

        Args:
            file (IO[str]): 解放するファイル
        """

        file.seek(0)
        msvcrt.locking(file.fileno(), msvcrt.LK_UNLCK, 1)

else:
    import fcntl

    def _lock_file(file: IO[str]) -> None:
        """
        ファイル全体を、待たずに排他ロックする。

        Args:
            file (IO[str]): ロックするファイル
        """

        fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock_file(file: IO[str]) -> None:
        """
        _lock_file() でロックしたファイルを解放する。

        Args:
            file (IO[str]): 解放するファイル
        """

        fcntl.flock(file.fileno(), fcntl.LOCK_UN)


PRODUCT_VERSION = '1.0.0'


class SeparationMode(StrEnum):
    """声の抽出に使う処理方式。"""

    Subtract = 'subtract'
    Separate = 'separate'
    Denoise = 'denoise'
    Ensemble = 'ensemble'


class Stem(StrEnum):
    """保存する音声の種類。"""

    Vocals = 'vocals'
    Inst = 'inst'
    Both = 'both'


ProgressCallback = Callable[[str, str], None]


@dataclass(slots=True)
class SeparationResult:
    """抽出した声とインスト、または保存先と処理情報を返す。"""

    mode: SeparationMode
    model_names: tuple[str, ...]
    input_sample_rate: int
    input_channels: int
    sample_rate: int
    frames: int
    channels: int
    output_peak: float
    elapsed_seconds: float
    cancellation: CancellationResult | None = None
    output_path: Path | None = None
    audio: Audio | None = None
    vocals: Audio | None = None
    instrumental: Audio | None = None
    reference_applied: bool = False

    def metadata(self) -> dict[str, Any]:
        """
        波形を含まない、JSON へ保存できる処理情報を返す。

        Returns:
            dict[str, Any]: 入出力の形式、処理時間、参照減算の結果を含む処理情報
        """

        return {
            'mode': self.mode.value,
            'model_names': list(self.model_names),
            'input_sample_rate': self.input_sample_rate,
            'input_channels': self.input_channels,
            'sample_rate': self.sample_rate,
            'frames': self.frames,
            'channels': self.channels,
            'output_peak': self.output_peak,
            'elapsed_seconds': self.elapsed_seconds,
            'output_path': str(self.output_path) if self.output_path is not None else None,
            'reference': 'applied' if self.reference_applied else 'none',
            'cancellation': self.cancellation.metadata() if self.cancellation is not None else None,
        }


def output_path_for(
    input_path: str | Path,
    mode: SeparationMode | str,
    stem: Stem | str = Stem.Vocals,
    output_dir: str | Path | None = None,
) -> Path:
    """
    入力名と処理方式から仕様に沿った FLAC 保存先を返す。

    Args:
        input_path (str | Path): 処理対象の音声ファイル
        mode (SeparationMode | str): 声の抽出に使う処理方式
        stem (Stem | str): 保存する音声の種類
        output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)

    Returns:
        Path: モードと音声の種類を含む FLAC の保存先
    """

    source = Path(input_path)
    selected_mode = SeparationMode(mode)
    selected_stem = Stem(stem)
    suffix = '-inst' if selected_stem is Stem.Inst else ''
    if selected_mode is SeparationMode.Subtract:
        suffix = ''
    directory = Path(output_dir) if output_dir is not None else source.parent
    return directory / f'{source.stem}.voisolate-{selected_mode.value}{suffix}.flac'


def work_directory_for(
    input_path: str | Path, mode: SeparationMode | str, output_dir: str | Path | None = None
) -> Path:
    """
    入力ごとに各工程の音声を置く作業フォルダを返す。

    処理が途中で止まっても完成した工程の音声はここに残り、同じ条件の再実行でそのまま使われます。
    最終出力の保存が終わると、このフォルダは削除されます。

    Args:
        input_path (str | Path): 処理対象の音声ファイル
        mode (SeparationMode | str): 声の抽出に使う処理方式
        output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)

    Returns:
        Path: 出力先フォルダ内の隠しフォルダ
    """

    output_path = output_path_for(input_path, mode, Stem.Vocals, output_dir)
    return output_path.parent / f'.{Path(input_path).stem}.voisolate-{SeparationMode(mode).value}.work'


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


def _write_flac(
    path: Path,
    source: AudioSource,
    mode: SeparationMode,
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
        mode (SeparationMode): 専用タグに記録する処理モード
        stem (str): 専用タグに記録する音声の種類
        reference (str): 参照減算を適用した場合は applied、それ以外は none
        on_progress_detail (DetailedProgressCallback | None): 保存済みサンプル数と配置完了の通知先

    Returns:
        float: 保存時の音量調整を適用した波形のピーク
    """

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
        tags['VOISOLATE_VERSION'] = PRODUCT_VERSION
        tags['VOISOLATE_MODE'] = mode.value
        tags['VOISOLATE_STEM'] = stem
        tags['VOISOLATE_REFERENCE'] = reference
        tags.save()
        AudioOutput.publish(temporary_path, path, overwrite=True)
    report_progress(
        on_progress_detail,
        ProgressUpdate('save', frames, frames, 'samples', 'Write FLAC', str(path), 'completed'),
    )
    return stored_peak


class Separator:
    """同じ参照音源と分離モデルを使い、複数の入力から声を抽出する。"""

    def __init__(
        self,
        *,
        mode: SeparationMode | str = SeparationMode.Ensemble,
        references: Sequence[str | Path | ReferenceTracks] = (),
        is_aggressive: bool = False,
        cache_dir: str | Path | None = None,
        on_progress: ProgressCallback | None = None,
        on_progress_detail: DetailedProgressCallback | None = None,
    ) -> None:
        """
        処理方式、参照音源、キャッシュ先、進捗通知先を設定する。

        Args:
            mode (SeparationMode | str): 声の抽出に使う処理方式
            references (Sequence[str | Path | ReferenceTracks]): 先に減算する参照音源
            is_aggressive (bool): 参照音の除去を優先する強力モードを使うか
            cache_dir (str | Path | None): 分離モデルの重みを保存するキャッシュフォルダ (省略時は環境変数 `VOISOLATE_CACHE_DIR` または既定値を使う)
            on_progress (ProgressCallback | None): 工程名と入力名を受け取る進捗通知先
            on_progress_detail (DetailedProgressCallback | None): 各工程の完了数と総数を受け取る詳細通知先
        """

        self.mode = SeparationMode(mode)
        self._reference_paths = tuple(
            Path(path).resolve()
            for reference in references
            for path in (reference.paths if isinstance(reference, ReferenceTracks) else (reference,))
        )
        self._on_progress_detail = on_progress_detail
        self._is_aggressive = is_aggressive
        self._cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._canceller = (
            Canceller(references, is_aggressive=is_aggressive, on_progress_detail=on_progress_detail)
            if references
            else None
        )
        self._models: dict[RoformerMode, RoformerSeparator] = {}
        self._temporary: TemporaryDirectory[str] | None = None
        self._is_closed = False
        self._on_progress = on_progress

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """モデル、参照音源、一時ファイルを解放する。"""

        for model in self._models.values():
            model.release()
        self._models.clear()
        if self._canceller is not None:
            self._canceller.close()
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
        self._is_closed = True
        gc.collect()

    def separate(
        self,
        audio: Audio,
        sample_rate: int,
        *,
        should_match_input_format: bool = False,
        stem: Stem | str = Stem.Vocals,
    ) -> SeparationResult:
        """
        NumPy 波形から声を抽出し、float32 の結果を返す。

        Args:
            audio (Audio): フレーム数とチャンネル数の2次元波形
            sample_rate (int): 入力波形のサンプルレート
            should_match_input_format (bool): 入力のサンプルレートとチャンネル数へ戻すか
            stem (Stem | str): 取得する音声の種類

        Returns:
            SeparationResult: float32 の声とインストを含む処理結果
        """

        if self._is_closed:
            raise ValueError('Separator is closed.')
        array = np.asarray(audio, dtype=np.float32)
        with TemporaryDirectory(prefix='voisolate-array-') as temporary:
            source = Path(temporary) / 'input.wav'
            target = Path(temporary) / 'output.flac'
            sf.write(source, array, sample_rate, subtype='FLOAT')
            # 量子化前の float32 波形を返すため、作業フォルダの WAV を読んでから片付ける
            result, work, vocals_path = self._separate_to_files(
                source,
                target,
                overwrite=True,
                should_match_input_format=should_match_input_format,
                stem=stem,
                output_dir=None,
                keep_intermediate=False,
            )
            if self.mode is SeparationMode.Subtract:
                result.audio, _ = _read_audio(vocals_path)
            else:
                result.vocals, _ = _read_audio(vocals_path)
                result.audio = result.vocals
                if Stem(stem) is not Stem.Vocals:
                    result.instrumental, _ = _read_audio(work / 'instrumental.wav')
            shutil.rmtree(work, ignore_errors=True)
            return result

    def separate_file(
        self,
        input_path: str | Path,
        output_path: str | Path | None = None,
        *,
        overwrite: bool = False,
        should_match_input_format: bool = False,
        stem: Stem | str = Stem.Vocals,
        output_dir: str | Path | None = None,
        keep_intermediate: bool = False,
    ) -> SeparationResult:
        """
        音声ファイルを処理し、24-bit FLAC と専用タグへ保存する。

        Args:
            input_path (str | Path): 処理対象の音声ファイル
            output_path (str | Path | None): 明示する FLAC の保存先 (命名規則から決める場合は None)
            overwrite (bool): 既存の出力を作り直すか
            should_match_input_format (bool): 入力のサンプルレートとチャンネル数へ戻すか
            stem (Stem | str): 保存する音声の種類
            output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)
            keep_intermediate (bool): 各工程の音声も保存するか

        Returns:
            SeparationResult: 保存先と処理情報 (波形は含まない。float32 の波形が必要なら separate() を使う)
        """

        result, work, _ = self._separate_to_files(
            input_path,
            output_path,
            overwrite=overwrite,
            should_match_input_format=should_match_input_format,
            stem=stem,
            output_dir=output_dir,
            keep_intermediate=keep_intermediate,
        )
        shutil.rmtree(work, ignore_errors=True)
        return result

    def _separate_to_files(
        self,
        input_path: str | Path,
        output_path: str | Path | None,
        *,
        overwrite: bool,
        should_match_input_format: bool,
        stem: Stem | str,
        output_dir: str | Path | None,
        keep_intermediate: bool,
    ) -> tuple[SeparationResult, Path, Path]:
        """
        各工程の音声を作業フォルダの float32 WAV として進め、完成した FLAC を配置する。

        作業フォルダに同じ条件で完成した工程の音声が残っていれば、その工程を再実行せずに使います。
        処理が途中で失敗しても作業フォルダは残し、呼び出し元が結果を読み終えてから削除します。
        作業フォルダは処理中だけロックし、同じ入力を別のプロセスが同時に処理しようとした場合はエラーにします。

        Args:
            input_path (str | Path): 処理対象の音声ファイル
            output_path (str | Path | None): 明示する FLAC の保存先 (命名規則から決める場合は None)
            overwrite (bool): 既存の出力を作り直すか
            should_match_input_format (bool): 入力のサンプルレートとチャンネル数へ戻すか
            stem (Stem | str): 保存する音声の種類
            output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)
            keep_intermediate (bool): 各工程の音声も保存するか

        Returns:
            tuple[SeparationResult, Path, Path]: 波形を含まない処理結果、工程の WAV が残る作業フォルダ、保存に使った声 (subtract では減算後) の WAV
        """

        if self._is_closed:
            raise ValueError('Separator is closed.')
        started_at = time.perf_counter()
        input_path = Path(input_path).resolve()
        selected_stem = Stem(stem)
        if self.mode is SeparationMode.Subtract:
            selected_stem = Stem.Vocals
        if output_path is None:
            output_path = output_path_for(input_path, self.mode, selected_stem, output_dir)
        output_path = Path(output_path).resolve()
        protected = (input_path, *self._reference_paths)
        paired_output = output_path_for(input_path, self.mode, Stem.Inst, output_dir).resolve()
        effective_overwrite = overwrite or (
            selected_stem is Stem.Both and (output_path.exists() or paired_output.exists())
        )
        self._validate_output(output_path, protected, effective_overwrite)
        self._progress('decode', input_path.name)
        report_progress(self._on_progress_detail, ProgressUpdate('decode', detail=input_path.name))
        with AudioSource(
            input_path,
            on_decode=lambda completed: report_progress(
                self._on_progress_detail,
                ProgressUpdate(
                    'decode',
                    completed,
                    unit='microseconds',
                    detail=input_path.name,
                ),
            ),
        ) as source:
            input_rate, input_frames, input_channels = source.sample_rate, source.frames, source.channels
        report_progress(
            self._on_progress_detail,
            ProgressUpdate(
                'decode',
                detail=f'{input_rate:,} Hz · {input_channels} channels · {input_frames / input_rate:.2f}s',
                status='completed',
            ),
        )
        # 作業フォルダは出力先の隣に置き、入力・参照・強力モードが同じ実行だけが工程の音声を引き継ぐ
        work = output_path.parent / work_directory_for(input_path, self.mode).name
        manifest_path = work / 'stages.json'
        conditions = self._stage_conditions(input_path)
        work.mkdir(parents=True, exist_ok=True)
        # ロックを取ってから前回の条件を読み、条件が違えばロックファイル以外を消して作り直す
        ## Windows では開いているロックファイルを消せないので、フォルダごとの削除はロックを外した後に行う
        lock = _WorkLock(work)
        should_remove = False
        try:
            manifest = _read_manifest(manifest_path)
            if manifest is not None and any(manifest.get(key) != value for key, value in conditions.items()):
                _remove_stage_files(work)
                manifest = None
            try:
                return self._run_stages(
                    input_path,
                    output_path,
                    work,
                    manifest_path,
                    conditions,
                    manifest,
                    input_rate,
                    input_frames,
                    input_channels,
                    selected_stem,
                    output_dir,
                    keep_intermediate,
                    should_match_input_format,
                    protected,
                    effective_overwrite,
                    started_at,
                )
            except _NoReferenceMatch:
                should_remove = True
                raise
        finally:
            lock.release()
            if should_remove:
                shutil.rmtree(work, ignore_errors=True)

    def _run_stages(
        self,
        input_path: Path,
        output_path: Path,
        work: Path,
        manifest_path: Path,
        conditions: dict[str, Any],
        manifest: dict[str, Any] | None,
        input_rate: int,
        input_frames: int,
        input_channels: int,
        selected_stem: Stem,
        output_dir: str | Path | None,
        keep_intermediate: bool,
        should_match_input_format: bool,
        protected: tuple[Path, ...],
        effective_overwrite: bool,
        started_at: float,
    ) -> tuple[SeparationResult, Path, Path]:
        """
        ロック済みの作業フォルダで各工程を進め、完成した FLAC を配置する。

        Args:
            input_path (Path): 処理対象の音声ファイル
            output_path (Path): 声の FLAC の保存先
            work (Path): ロック済みの作業フォルダ
            manifest_path (Path): 工程を引き継ぐ条件の記録先
            conditions (dict[str, Any]): 今回の実行の条件
            manifest (dict[str, Any] | None): 作業フォルダに残っていた前回の条件 (一致しなければ None)
            input_rate (int): 入力のサンプルレート
            input_frames (int): 入力のサンプル数
            input_channels (int): 入力のチャンネル数
            selected_stem (Stem): 保存する音声の種類
            output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)
            keep_intermediate (bool): 各工程の音声も保存するか
            should_match_input_format (bool): 入力のサンプルレートとチャンネル数へ戻すか
            protected (tuple[Path, ...]): 出力で上書きしてはいけない入力と参照
            effective_overwrite (bool): 既存の出力を置き換えるか
            started_at (float): 処理開始時刻 (perf_counter)

        Returns:
            tuple[SeparationResult, Path, Path]: 波形を含まない処理結果、作業フォルダ、保存に使った声の WAV
        """

        cancellation: CancellationResult | None = None
        reference_applied = False
        output_rate: int
        model_input = input_path
        vocals_path = input_path
        if self._canceller is not None:
            model_input = work / 'subtracted.wav'
            if manifest is not None and 'reference_applied' in manifest and model_input.exists():
                reference_applied = bool(manifest['reference_applied'])
                self._reuse_stage('subtract', model_input)
            else:
                self._progress('subtract', input_path.name)
                # 条件の記録前に止まった実行の WAV は信用せず、作り直す
                model_input.unlink(missing_ok=True)
                cancellation = self._canceller.cancel_file(input_path, model_input)
                reference_applied = any(region.status == 'applied' for region in cancellation.regions)
                _write_manifest(manifest_path, {**conditions, 'reference_applied': reference_applied})
        elif manifest is None:
            _write_manifest(manifest_path, conditions)
        if self.mode is SeparationMode.Subtract:
            if not reference_applied:
                # 一致なしのスキップは失敗ではないので、呼び出し元がロックを外した後に作業フォルダを消す
                raise _NoReferenceMatch('No reference matched; input was skipped.')
            report_progress(self._on_progress_detail, ProgressUpdate('save', 0, 1, 'files'))
            with AudioSource(model_input) as subtracted:
                output_rate = subtracted.sample_rate
                output_frames, output_channels = subtracted.frames, subtracted.channels
                output_peak = _write_flac(
                    output_path,
                    subtracted,
                    self.mode,
                    'subtracted',
                    'applied',
                    on_progress_detail=self._on_progress_detail,
                )
            report_progress(self._on_progress_detail, ProgressUpdate('save', 1, 1, 'files', status='completed'))
            self._progress('save', str(output_path))
            vocals_path = model_input
        else:
            vocals_path, output_rate, stages = self._run_models(model_input, work, input_path.name)
            report_progress(self._on_progress_detail, ProgressUpdate('save', detail='Prepare output audio'))
            if should_match_input_format:
                matched_path = work / 'vocals-matched.wav'
                _resample_to_wav(
                    vocals_path, matched_path, input_rate, input_channels, input_frames, on_progress_detail=None
                )
                vocals_path = matched_path
                output_rate = input_rate
            reference_value = 'applied' if reference_applied else 'none'
            instrumental_path = work / 'instrumental.wav'
            if selected_stem is not Stem.Vocals:
                _write_instrumental_wav(
                    input_path, vocals_path, output_rate, instrumental_path, on_progress_detail=self._on_progress_detail
                )
            intermediate_stages: list[tuple[int, str, Path]] = []
            outputs: list[tuple[Path, Path, str]] = []
            if keep_intermediate:
                # 工程番号は参照の有無にかかわらず固定し、ファイル名の昇順が常に同じ工程順になるようにする
                # 中間音声のタグにはその工程のモード名を書き、再入力時にどの処理の結果か分かるようにする
                if reference_applied:
                    intermediate_stages.append((1, 'subtract', model_input))
                for stage_number, stage_name in ((2, 'separate'), (3, 'denoise')):
                    if stage_name in stages:
                        intermediate_stages.append((stage_number, stage_name, stages[stage_name]))
            if selected_stem in (Stem.Vocals, Stem.Both):
                outputs.append((output_path, vocals_path, 'vocals'))
            if selected_stem in (Stem.Inst, Stem.Both):
                inst_path = output_path_for(input_path, self.mode, Stem.Inst, output_dir)
                outputs.append((inst_path, instrumental_path, 'inst'))
            # 完成したファイルだけを数え、中間音声と両ステムの保存先も同じ通知から表示する
            total_outputs = len(intermediate_stages) + len(outputs)
            completed_outputs = 0
            report_progress(self._on_progress_detail, ProgressUpdate('save', 0, total_outputs, 'files'))
            for stage_number, stage_name, stage_path in intermediate_stages:
                intermediate_path = output_path.with_name(
                    f'{input_path.stem}.voisolate-{self.mode.value}.{stage_number}-{stage_name}.flac'
                )
                with AudioSource(stage_path) as stage_audio:
                    _write_flac(
                        intermediate_path,
                        stage_audio,
                        SeparationMode(stage_name),
                        'vocals',
                        reference_value,
                        on_progress_detail=self._on_progress_detail,
                    )
                completed_outputs += 1
                report_progress(
                    self._on_progress_detail,
                    ProgressUpdate('save', completed_outputs, total_outputs, 'files'),
                )
            output_peak = 0.0
            with AudioSource(vocals_path) as vocals:
                output_frames, output_channels = vocals.frames, vocals.channels
            for path, audio_path, output_stem in outputs:
                if output_stem == 'inst':
                    self._validate_output(path, protected, effective_overwrite)
                with AudioSource(audio_path) as audio:
                    peak = _write_flac(
                        path,
                        audio,
                        self.mode,
                        output_stem,
                        reference_value,
                        on_progress_detail=self._on_progress_detail,
                    )
                # 結果のピークは output_path に置くファイルのもの (声。インストだけを保存するときはインスト)
                if output_stem == 'vocals' or selected_stem is Stem.Inst:
                    output_peak = peak
                completed_outputs += 1
                report_progress(
                    self._on_progress_detail,
                    ProgressUpdate('save', completed_outputs, total_outputs, 'files'),
                )
            report_progress(
                self._on_progress_detail,
                ProgressUpdate('save', total_outputs, total_outputs, 'files', status='completed'),
            )
            if selected_stem is Stem.Inst:
                output_path = output_path_for(input_path, self.mode, Stem.Inst, output_dir).resolve()
            self._progress('save', str(output_path))
        result = SeparationResult(
            mode=self.mode,
            model_names=self.get_model_names(self.mode),
            input_sample_rate=input_rate,
            input_channels=input_channels,
            sample_rate=output_rate,
            frames=output_frames,
            channels=output_channels,
            output_peak=output_peak,
            elapsed_seconds=time.perf_counter() - started_at,
            cancellation=cancellation,
            output_path=output_path,
            reference_applied=reference_applied,
        )
        return result, work, vocals_path

    def _stage_conditions(self, input_path: Path) -> dict[str, Any]:
        """
        作業フォルダの工程音声を引き継いでよい条件 (入力・参照・強力モード・製品版) をまとめる。

        Args:
            input_path (Path): 処理対象の音声ファイル

        Returns:
            dict[str, Any]: JSON へ保存できる条件
        """

        return {
            'version': PRODUCT_VERSION,
            'input': _file_signature(input_path),
            'references': [_file_signature(path) for path in self._reference_paths],
            'is_aggressive': self._is_aggressive,
        }

    def _reuse_stage(self, stage: ProgressStage, path: Path) -> None:
        """
        前回の実行で完成した工程の音声をそのまま使うことを通知する。

        Args:
            stage (ProgressStage): 再実行しない工程
            path (Path): 完成している工程の音声
        """

        if stage == 'subtract':
            for skipped in ('search', 'align'):
                report_progress(self._on_progress_detail, ProgressUpdate(skipped, status='skipped'))
        report_progress(
            self._on_progress_detail, ProgressUpdate(stage, detail=f'Reused {path.name}', status='completed')
        )

    def _run_models(self, source: Path, work: Path, filename: str) -> tuple[Path, int, dict[str, Path]]:
        """
        モデル出力を作業フォルダの WAV として用意し、アンサンブルでは2つの出力を合成する。

        Args:
            source (Path): モデルへ渡す入力音声
            work (Path): 今回のモデル出力を置く作業フォルダ
            filename (str): 工程通知で表示する元の入力名

        Returns:
            tuple[Path, int, dict[str, Path]]: 抽出した声の WAV、サンプルレート、モデルごとの WAV
        """

        vocals_path = work / 'vocals.wav'
        if self.mode is SeparationMode.Separate:
            target = work / 'separate.wav'
            self._run_model_stage('separate', 'Big Beta 7', source, target, filename)
            return target, sf.info(target).samplerate, {'separate': target}
        if self.mode is SeparationMode.Denoise:
            target = work / 'denoise.wav'
            self._run_model_stage('denoise', 'Bleed Suppressor', source, target, filename)
            return target, sf.info(target).samplerate, {'denoise': target}
        # アンサンブルは同じ入力を両モデルへ渡し、それぞれの推論完了を通知する
        first = work / 'separate.wav'
        self._run_model_stage('separate', 'Big Beta 7', source, first, filename)
        second = work / 'denoise.wav'
        self._run_model_stage('denoise', 'Bleed Suppressor', source, second, filename)
        self._progress('ensemble', filename)
        if vocals_path.exists():
            self._reuse_stage('ensemble', vocals_path)
            rate = sf.info(vocals_path).samplerate
        else:
            rate = combine_min_fft(first, second, vocals_path, on_progress_detail=self._on_progress_detail)
        return vocals_path, rate, {'separate': first, 'denoise': second}

    def _run_model_stage(self, mode: RoformerMode, label: str, source: Path, target: Path, filename: str) -> None:
        """
        モデル出力がまだなければ推論し、完成済みならその WAV を使う。

        Args:
            mode (RoformerMode): 今回使うモデルのモード
            label (str): 従来の工程通知に渡すモデル名
            source (Path): モデルへ渡す入力音声
            target (Path): 抽出した音声の保存先
            filename (str): 工程通知で表示する元の入力名
        """

        if target.exists():
            self._reuse_stage(mode, target)
            return
        self._progress(label, filename)
        self._separate_model(mode, source, target)
        report_progress(self._on_progress_detail, ProgressUpdate(mode, status='completed'))

    def _get_model(self, mode: RoformerMode) -> RoformerSeparator:
        if self._temporary is None:
            self._temporary = TemporaryDirectory(prefix='voisolate-model-')
        model = self._models.get(mode)
        if model is None:
            try:
                model = RoformerSeparator(
                    mode,
                    Path(self._temporary.name),
                    cache_dir=self._cache_dir,
                    on_progress_detail=self._on_progress_detail,
                )
            except RuntimeError as exception:
                if 'out of memory' not in str(exception).casefold() or not self._models:
                    raise
                for waiting in self._models.values():
                    waiting.move_to('cpu')
                model = RoformerSeparator(
                    mode,
                    Path(self._temporary.name),
                    cache_dir=self._cache_dir,
                    on_progress_detail=self._on_progress_detail,
                )
            self._models[mode] = model
        return model

    def _separate_model(self, mode: RoformerMode, source: Path, target: Path) -> None:
        """
        GPU メモリ不足時に待機中モデルを CPU へ退避して一度だけ再試行する。

        Args:
            mode (RoformerMode): 今回使うモデルのモード
            source (Path): モデルへ渡す入力音声
            target (Path): 抽出した音声の保存先
        """

        model = self._get_model(mode)
        report_progress(self._on_progress_detail, ProgressUpdate(mode, detail='Prepare model input'))
        model.restore_device()
        try:
            model.separate_file(source, target)
        except RuntimeError as exception:
            if 'out of memory' not in str(exception).casefold() or len(self._models) < 2:
                raise
            for waiting_mode, waiting in self._models.items():
                if waiting_mode != mode:
                    waiting.move_to('cpu')
            model.separate_file(source, target)

    def _progress(self, stage: str, filename: str) -> None:
        if self._on_progress is not None:
            self._on_progress(stage, filename)

    @staticmethod
    def get_model_names(mode: SeparationMode | str) -> tuple[str, ...]:
        """
        指定方式で使うモデル名を返す。

        Args:
            mode (SeparationMode | str): 声の抽出に使う処理方式

        Returns:
            tuple[str, ...]: 処理順に並んだモデルファイル名
        """

        selected = SeparationMode(mode)
        if selected is SeparationMode.Subtract:
            return ()
        modes: tuple[RoformerMode, ...] = ('denoise',)
        if selected is SeparationMode.Separate:
            modes = ('separate',)
        elif selected is SeparationMode.Ensemble:
            modes = ('separate', 'denoise')
        return tuple(ROFORMER_MODE_CONFIGS[item].model_name for item in modes)

    @staticmethod
    def _validate_output(output_path: Path, protected_paths: Sequence[Path], overwrite: bool) -> None:
        if output_path in protected_paths or any(
            path.exists() and output_path.exists() and output_path.samefile(path) for path in protected_paths
        ):
            raise ValueError('Output must differ from the input and reference files.')
        if output_path.suffix.lower() not in ('.flac', '.wav'):
            raise ValueError('Output must use the .flac extension.')
        if output_path.exists() and not overwrite:
            raise FileExistsError(output_path)


def _read_audio(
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


def _resample_to_wav(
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


def _adjust_channels(audio: Audio, channels: int) -> Audio:
    if audio.shape[1] == 1 and channels == 2:
        return np.repeat(audio, 2, axis=1)
    if audio.shape[1] > channels:
        return audio[:, :channels]
    if audio.shape[1] < channels:
        return np.pad(audio, ((0, 0), (0, channels - audio.shape[1])))
    return audio


def _write_instrumental_wav(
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
    _resample_to_wav(
        input_path,
        target_path,
        sample_rate,
        vocals_info.channels,
        vocals_info.frames,
        on_progress_detail=on_progress_detail,
        subtract_path=vocals_path,
    )


class _NoReferenceMatch(ValueError):
    """subtract で参照が一致せず、入力をスキップしたことを表す。"""


def _remove_stage_files(work: Path) -> None:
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


class _WorkLock:
    """
    作業フォルダを使う間だけ OS のファイルロックを持ち、別プロセスの同じ入力の処理と衝突しないようにする。

    ロックはプロセスの終了で OS が解放するので、強制終了しても残ったロックが次の実行を妨げることはありません。
    """

    def __init__(self, work: Path) -> None:
        self._path = work / 'lock'
        self._file = self._path.open('a+')
        try:
            _lock_file(self._file)
        except OSError:
            self._file.close()
            raise RuntimeError(f'Another process is already processing this input (work folder: {work}).') from None

    def release(self) -> None:
        """ロックを解放する。作業フォルダの削除はこの後に行う。"""

        if self._file.closed:
            return
        try:
            _unlock_file(self._file)
        finally:
            self._file.close()


def _file_signature(path: Path) -> list[Any]:
    status = path.stat()
    return [str(path), status.st_size, status.st_mtime_ns]


def _read_manifest(path: Path) -> dict[str, Any] | None:
    try:
        loaded = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
    temporary_path = path.with_name(f'{path.name}.part')
    temporary_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary_path.replace(path)


def separate(
    audio: Audio,
    sample_rate: int,
    *,
    mode: SeparationMode | str = SeparationMode.Ensemble,
    references: Sequence[str | Path | ReferenceTracks] = (),
    is_aggressive: bool = False,
    should_match_input_format: bool = False,
    stem: Stem | str = Stem.Vocals,
    cache_dir: str | Path | None = None,
) -> SeparationResult:
    """
    NumPy 波形を1回処理し、float32 の声とインストを返す。

    Args:
        audio (Audio): フレーム数とチャンネル数の2次元波形
        sample_rate (int): 入力波形のサンプルレート
        mode (SeparationMode | str): 声の抽出に使う処理方式
        references (Sequence[str | Path | ReferenceTracks]): 先に減算する参照音源
        is_aggressive (bool): 参照音の除去を優先する強力モードを使うか
        should_match_input_format (bool): 入力のサンプルレートとチャンネル数へ戻すか
        stem (Stem | str): 取得する音声の種類
        cache_dir (str | Path | None): 分離モデルの重みを保存するキャッシュフォルダ (省略時は環境変数または既定値を使う)

    Returns:
        SeparationResult: float32 の声とインストを含む処理結果
    """

    with Separator(mode=mode, references=references, is_aggressive=is_aggressive, cache_dir=cache_dir) as separator:
        return separator.separate(audio, sample_rate, should_match_input_format=should_match_input_format, stem=stem)


def separate_file(
    input_path: str | Path,
    output_path: str | Path | None = None,
    *,
    mode: SeparationMode | str = SeparationMode.Ensemble,
    references: Sequence[str | Path | ReferenceTracks] = (),
    is_aggressive: bool = False,
    overwrite: bool = False,
    should_match_input_format: bool = False,
    stem: Stem | str = Stem.Vocals,
    output_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
) -> SeparationResult:
    """
    音声ファイルを1回処理し、24-bit FLAC とタグを保存する。

    Args:
        input_path (str | Path): 処理対象の音声ファイル
        output_path (str | Path | None): 明示する FLAC の保存先 (命名規則から決める場合は None)
        mode (SeparationMode | str): 声の抽出に使う処理方式
        references (Sequence[str | Path | ReferenceTracks]): 先に減算する参照音源
        is_aggressive (bool): 参照音の除去を優先する強力モードを使うか
        overwrite (bool): 既存の出力を作り直すか
        should_match_input_format (bool): 入力のサンプレートとチャンネル数へ戻すか
        stem (Stem | str): 保存する音声の種類
        output_dir (str | Path | None): 出力先フォルダ (入力の隣へ保存する場合は None)
        cache_dir (str | Path | None): 分離モデルの重みを保存するキャッシュフォルダ (省略時は環境変数または既定値を使う)

    Returns:
        SeparationResult: 保存先と処理情報 (波形は含まない)
    """

    with Separator(mode=mode, references=references, is_aggressive=is_aggressive, cache_dir=cache_dir) as separator:
        return separator.separate_file(
            input_path,
            output_path,
            overwrite=overwrite,
            should_match_input_format=should_match_input_format,
            stem=stem,
            output_dir=output_dir,
        )

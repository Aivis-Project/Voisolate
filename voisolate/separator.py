"""参照減算と音源分離モデルを組み合わせる公開 API。"""

from __future__ import annotations

import gc
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from tempfile import TemporaryDirectory
from types import TracebackType
from typing import Any, Self

import numpy as np
import soundfile as sf

from voisolate import VERSION
from voisolate.audio import Audio, AudioSource, ReferenceTracks
from voisolate.canceller import CancellationResult, Canceller
from voisolate.ensemble import combine_min_fft
from voisolate.progress import DetailedProgressCallback, ProgressStage, ProgressUpdate, report_progress
from voisolate.roformer import ROFORMER_MODE_CONFIGS, RoformerMode, RoformerSeparator
from voisolate.utils import (
    WorkLock,
    file_signature,
    output_path_for,
    read_audio,
    read_manifest,
    remove_stage_files,
    resample_to_wav,
    work_directory_for,
    write_flac,
    write_instrumental_wav,
    write_manifest,
)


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


class Separator:
    """同じ参照音源と分離モデルを使い、複数の入力から声を抽出する。"""

    class _NoReferenceMatch(ValueError):
        """subtract で参照が一致せず、入力をスキップしたことを表す。"""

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
                result.audio, _ = read_audio(vocals_path)
            else:
                result.vocals, _ = read_audio(vocals_path)
                result.audio = result.vocals
                if Stem(stem) is not Stem.Vocals:
                    result.instrumental, _ = read_audio(work / 'instrumental.wav')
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
        lock = WorkLock(work)
        should_remove = False
        try:
            manifest = read_manifest(manifest_path)
            if manifest is not None and any(manifest.get(key) != value for key, value in conditions.items()):
                remove_stage_files(work)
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
            except self._NoReferenceMatch:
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
                write_manifest(manifest_path, {**conditions, 'reference_applied': reference_applied})
        elif manifest is None:
            write_manifest(manifest_path, conditions)
        if self.mode is SeparationMode.Subtract:
            if not reference_applied:
                # 一致なしのスキップは失敗ではないので、呼び出し元がロックを外した後に作業フォルダを消す
                raise self._NoReferenceMatch('No reference matched; input was skipped.')
            report_progress(self._on_progress_detail, ProgressUpdate('save', 0, 1, 'files'))
            with AudioSource(model_input) as subtracted:
                output_rate = subtracted.sample_rate
                output_frames, output_channels = subtracted.frames, subtracted.channels
                output_peak = write_flac(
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
                resample_to_wav(
                    vocals_path, matched_path, input_rate, input_channels, input_frames, on_progress_detail=None
                )
                vocals_path = matched_path
                output_rate = input_rate
            reference_value = 'applied' if reference_applied else 'none'
            instrumental_path = work / 'instrumental.wav'
            if selected_stem is not Stem.Vocals:
                write_instrumental_wav(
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
                    write_flac(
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
                    peak = write_flac(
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
            'version': VERSION,
            'input': file_signature(input_path),
            'references': [file_signature(path) for path in self._reference_paths],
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

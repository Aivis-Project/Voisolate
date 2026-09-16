"""参照減算と音源分離モデルを組み合わせる公開 API。"""

from __future__ import annotations

import gc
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

from voisolate.audio import Audio, AudioOutput, AudioSource, ReferenceTracks
from voisolate.canceller import CancellationResult, Canceller
from voisolate.roformer import ROFORMER_MODE_CONFIGS, RoformerMode, RoformerSeparator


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


def read_voisolate_tags(path: str | Path) -> dict[str, str]:
    """
    FLAC の Voisolate 専用タグを読み取る。

    Args:
        path (str | Path): タグを読み取る音声ファイル

    Returns:
        dict[str, str]: 見つかった Voisolate 専用タグ (読み取れない場合は空の辞書)
    """

    try:
        from mutagen.flac import FLAC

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


def _write_flac(path: Path, audio: Audio, sample_rate: int, mode: SeparationMode, stem: str, reference: str) -> float:
    """波形をピーク処理して 24-bit FLAC へ原子的に保存する。"""

    array = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(array))) if array.size else 0.0
    scale = 1.0 / peak if peak > 1.0 else 1.0
    stored = np.asarray(array * np.float32(scale), dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='.voisolate-', dir=path.parent) as temporary:
        temporary_path = Path(temporary) / path.name
        sf.write(temporary_path, stored, sample_rate, format='FLAC', subtype='PCM_24')
        from mutagen.flac import FLAC

        tags = FLAC(str(temporary_path))
        tags['VOISOLATE_VERSION'] = PRODUCT_VERSION
        tags['VOISOLATE_MODE'] = mode.value
        tags['VOISOLATE_STEM'] = stem
        tags['VOISOLATE_REFERENCE'] = reference
        tags.save()
        AudioOutput.publish(temporary_path, path, overwrite=True)
    return float(np.max(np.abs(stored))) if stored.size else 0.0


class Separator:
    """同じ参照音源と分離モデルを使い、複数の入力から声を抽出する。"""

    def __init__(
        self,
        *,
        mode: SeparationMode | str = SeparationMode.Ensemble,
        references: Sequence[str | Path | ReferenceTracks] = (),
        is_aggressive: bool = False,
        on_progress: ProgressCallback | None = None,
    ) -> None:
        """
        処理方式、参照音源、進捗通知先を設定する。

        Args:
            mode (SeparationMode | str): 声の抽出に使う処理方式
            references (Sequence[str | Path | ReferenceTracks]): 先に減算する参照音源
            is_aggressive (bool): 参照音の除去を優先する強力モードを使うか
            on_progress (ProgressCallback | None): 工程名と入力名を受け取る進捗通知先
        """

        self.mode = SeparationMode(mode)
        self._reference_paths = tuple(
            Path(path).resolve()
            for reference in references
            for path in (reference.paths if isinstance(reference, ReferenceTracks) else (reference,))
        )
        self._canceller = Canceller(references, is_aggressive=is_aggressive) if references else None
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
            return self.separate_file(
                source,
                target,
                overwrite=True,
                should_match_input_format=should_match_input_format,
                stem=stem,
            )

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
            SeparationResult: 保存先と処理した波形を含む処理結果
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
        with AudioSource(input_path) as source:
            input_rate, input_frames, input_channels = source.sample_rate, source.frames, source.channels
        self._progress('decode', input_path.name)
        cancellation: CancellationResult | None = None
        reference_applied = False
        output_audio: Audio
        output_rate: int
        with TemporaryDirectory(prefix='.voisolate-', dir=output_path.parent) as temporary:
            work = Path(temporary)
            model_input = input_path
            if self._canceller is not None:
                self._progress('subtract', input_path.name)
                model_input = work / 'subtracted.wav'
                cancellation = self._canceller.cancel_file(input_path, model_input)
                reference_applied = any(region.status == 'applied' for region in cancellation.regions)
            if self.mode is SeparationMode.Subtract:
                if not reference_applied:
                    raise ValueError('No reference matched; input was skipped.')
                output_audio, output_rate = _read_audio(model_input)
                _write_flac(output_path, output_audio, output_rate, self.mode, 'subtracted', 'applied')
            else:
                output_audio, output_rate, stages = self._run_models(model_input, work, input_path.name)
                if should_match_input_format:
                    output_audio = _match_input_format(output_audio, output_rate, input_rate, input_frames, input_channels)
                    output_rate = input_rate
                reference_value = 'applied' if reference_applied else 'none'
                vocals = output_audio
                instrumental = _instrumental(input_path, vocals, output_rate)
                if keep_intermediate:
                    # 工程番号は参照の有無にかかわらず固定し、ファイル名の昇順が常に同じ工程順になるようにする
                    # 中間音声のタグにはその工程のモード名を書き、再入力時にどの処理の結果か分かるようにする
                    intermediate_stages: list[tuple[int, str, Audio]] = []
                    if reference_applied:
                        intermediate_stages.append((1, 'subtract', _read_audio(model_input)[0]))
                    for stage_number, stage_name in ((2, 'separate'), (3, 'denoise')):
                        if stage_name in stages:
                            intermediate_stages.append((stage_number, stage_name, stages[stage_name]))
                    for stage_number, stage_name, stage_audio in intermediate_stages:
                        _write_flac(
                            output_path.with_name(f'{input_path.stem}.voisolate-{self.mode.value}.{stage_number}-{stage_name}.flac'),
                            stage_audio, output_rate, SeparationMode(stage_name), 'vocals', reference_value,
                        )
                if selected_stem in (Stem.Vocals, Stem.Both):
                    _write_flac(output_path, vocals, output_rate, self.mode, 'vocals', reference_value)
                if selected_stem in (Stem.Inst, Stem.Both):
                    inst_path = output_path_for(input_path, self.mode, Stem.Inst, output_dir)
                    self._validate_output(inst_path, protected, effective_overwrite)
                    _write_flac(inst_path, instrumental, output_rate, self.mode, 'inst', reference_value)
                if selected_stem is Stem.Inst:
                    output_path = output_path_for(input_path, self.mode, Stem.Inst, output_dir).resolve()
                self._progress('save', str(output_path))
        return SeparationResult(
            mode=self.mode,
            model_names=self.get_model_names(self.mode),
            input_sample_rate=input_rate,
            input_channels=input_channels,
            sample_rate=output_rate,
            frames=len(output_audio),
            channels=output_audio.shape[1],
            output_peak=float(np.max(np.abs(output_audio))) if output_audio.size else 0.0,
            elapsed_seconds=time.perf_counter() - started_at,
            cancellation=cancellation,
            output_path=output_path,
            audio=output_audio,
            vocals=output_audio if self.mode is not SeparationMode.Subtract else None,
            instrumental=_instrumental(input_path, output_audio, output_rate) if self.mode is not SeparationMode.Subtract else None,
            reference_applied=reference_applied,
        )

    def _run_models(self, source: Path, work: Path, filename: str) -> tuple[Audio, int, dict[str, Audio]]:
        """モデル出力を読み込み、アンサンブルでは upstream の合成器を使う。"""

        if self.mode is SeparationMode.Separate:
            self._progress('Big Beta 7', filename)
            target = work / 'separate.wav'
            self._separate_model('separate', source, target)
            audio, rate = _read_audio(target)
            return audio, rate, {'separate': audio}
        if self.mode is SeparationMode.Denoise:
            self._progress('Bleed Suppressor', filename)
            target = work / 'denoise.wav'
            self._separate_model('denoise', source, target)
            audio, rate = _read_audio(target)
            return audio, rate, {'denoise': audio}
        self._progress('Big Beta 7', filename)
        first = work / 'separate.wav'
        self._separate_model('separate', source, first)
        self._progress('Bleed Suppressor', filename)
        second = work / 'denoise.wav'
        self._separate_model('denoise', source, second)
        self._progress('ensemble', filename)
        from audio_separator.separator.ensembler import Ensembler

        first_audio, rate = _read_audio(first)
        second_audio, second_rate = _read_audio(second)
        if rate != second_rate:
            raise RuntimeError('Model outputs have different sample rates.')
        import logging

        ensembled = Ensembler(logging.getLogger('voisolate.ensemble'), 'min_fft').ensemble([first_audio.T, second_audio.T])
        if ensembled is None:
            raise RuntimeError('Ensemble produced no output.')
        return np.asarray(ensembled.T, dtype=np.float32), rate, {'separate': first_audio, 'denoise': second_audio}

    def _get_model(self, mode: RoformerMode) -> RoformerSeparator:
        if self._temporary is None:
            self._temporary = TemporaryDirectory(prefix='voisolate-model-')
        model = self._models.get(mode)
        if model is None:
            try:
                model = RoformerSeparator(mode, Path(self._temporary.name))
            except RuntimeError as exception:
                if 'out of memory' not in str(exception).casefold() or not self._models:
                    raise
                for waiting in self._models.values():
                    waiting.move_to('cpu')
                model = RoformerSeparator(mode, Path(self._temporary.name))
            self._models[mode] = model
        return model

    def _separate_model(self, mode: RoformerMode, source: Path, target: Path) -> None:
        """GPU メモリ不足時に待機中モデルを CPU へ退避して一度だけ再試行する。"""

        model = self._get_model(mode)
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
        if output_path in protected_paths or any(path.exists() and output_path.exists() and output_path.samefile(path) for path in protected_paths):
            raise ValueError('Output must differ from the input and reference files.')
        if output_path.suffix.lower() not in ('.flac', '.wav'):
            raise ValueError('Output must use the .flac extension.')
        if output_path.exists() and not overwrite:
            raise FileExistsError(output_path)


def _read_audio(path: Path) -> tuple[Audio, int]:
    audio, sample_rate = sf.read(path, dtype='float32', always_2d=True)
    return np.asarray(audio, dtype=np.float32), sample_rate


def _resample_and_channels(audio: Audio, source_rate: int, target_rate: int, channels: int, frames: int) -> Audio:
    import soxr

    converted = np.asarray(soxr.resample(audio, source_rate, target_rate), dtype=np.float32)
    if converted.shape[1] == 1 and channels == 2:
        converted = np.repeat(converted, 2, axis=1)
    elif converted.shape[1] > channels:
        converted = converted[:, :channels]
    elif converted.shape[1] < channels:
        converted = np.pad(converted, ((0, 0), (0, channels - converted.shape[1])))
    if len(converted) < frames:
        converted = np.pad(converted, ((0, frames - len(converted)), (0, 0)))
    return converted[:frames]


def _match_input_format(audio: Audio, source_rate: int, target_rate: int, frames: int, channels: int) -> Audio:
    return _resample_and_channels(audio, source_rate, target_rate, channels, frames)


def _instrumental(input_path: Path, vocals: Audio, sample_rate: int) -> Audio:
    original, original_rate = _read_audio(input_path)
    if original_rate != sample_rate or original.shape != vocals.shape:
        original = _resample_and_channels(original, original_rate, sample_rate, vocals.shape[1], vocals.shape[0])
    return np.asarray(original - vocals, dtype=np.float32)


def separate(
    audio: Audio,
    sample_rate: int,
    *,
    mode: SeparationMode | str = SeparationMode.Ensemble,
    references: Sequence[str | Path | ReferenceTracks] = (),
    is_aggressive: bool = False,
    should_match_input_format: bool = False,
    stem: Stem | str = Stem.Vocals,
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

    Returns:
        SeparationResult: float32 の声とインストを含む処理結果
    """

    with Separator(mode=mode, references=references, is_aggressive=is_aggressive) as separator:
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

    Returns:
        SeparationResult: 保存先と処理した波形を含む処理結果
    """

    with Separator(mode=mode, references=references, is_aggressive=is_aggressive) as separator:
        return separator.separate_file(
            input_path,
            output_path,
            overwrite=overwrite,
            should_match_input_format=should_match_input_format,
            stem=stem,
            output_dir=output_dir,
        )

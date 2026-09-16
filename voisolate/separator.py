"""参照音源による減算と分離モデルを組み合わせ、声を抽出する。"""

import shutil
import subprocess
import time
from collections.abc import Sequence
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


class SeparationMode(StrEnum):
    """声の抽出に使う処理方式。"""

    Separate = 'separate'
    SeparateAndDenoise = 'separate-and-denoise'
    Denoise = 'denoise'


MODELS_BY_MODE: dict[SeparationMode, tuple[RoformerMode, ...]] = {
    SeparationMode.Separate: ('separate',),
    SeparationMode.SeparateAndDenoise: ('separate', 'denoise'),
    SeparationMode.Denoise: ('denoise',),
}


@dataclass(slots=True)
class SeparationResult:
    """抽出した声の波形または保存先と、使用した処理方式を返す。"""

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

    def metadata(self) -> dict[str, Any]:
        """
        波形を含まない、JSON へ保存できる処理情報を返す。

        Returns:
            dict[str, Any]: 処理方式、音声形式、参照減算の記録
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
            'cancellation': self.cancellation.metadata() if self.cancellation is not None else None,
        }


class Separator:
    """同じ参照音源と分離モデルを使い、複数の入力から声を抽出する。"""

    def __init__(
        self,
        *,
        mode: SeparationMode | str = SeparationMode.SeparateAndDenoise,
        references: Sequence[str | Path | ReferenceTracks] = (),
        is_aggressive: bool = False,
    ) -> None:
        """
        処理方式と任意の参照音源を設定する。

        Args:
            mode (SeparationMode | str): 音源分離、音源分離とノイズ除去、ノイズ除去のいずれか
            references (Sequence[str | Path | ReferenceTracks]): 入力に混ざる曲や BGM の参照音源
            is_aggressive (bool): 参照減算で、残す声への影響を許容して除去を優先するか
        """

        # 処理方式は公開境界で確認し、以降は対応するモデルだけを選ぶ
        self.mode = SeparationMode(mode)
        # 保存先の検査で、同時に使用する参照の全ファイルを保護する
        self._reference_paths = tuple(
            Path(path).resolve()
            for reference in references
            for path in (reference.paths if isinstance(reference, ReferenceTracks) else (reference,))
        )
        # 同じ参照の検索結果を次の入力でも使い、close() で参照ファイルを閉じる
        self._canceller = Canceller(references, is_aggressive=is_aggressive) if len(references) > 0 else None
        # モデルは最初の推論で読み、同じ方式の次の入力でも使う
        self._model: RoformerSeparator | None = None
        # モデル内部の作業ファイルは、このインスタンスの寿命に合わせて回収する
        self._temporary: TemporaryDirectory[str] | None = None
        # close() 後は、解放済みモデルを再び使う前にエラーを返す
        self._is_closed = False

    def __enter__(self) -> Self:
        """
        with 文でモデルと参照音源の使用を開始する。

        Returns:
            Self: この分離器
        """

        return self

    def __exit__(
        self,
        exception_type: type[BaseException] | None,
        exception: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """
        with 文を抜けるときにモデルと作業ファイルを解放する。

        Args:
            exception_type (type[BaseException] | None): 発生した例外の型
            exception (BaseException | None): 発生した例外
            traceback (TracebackType | None): 例外のトレースバック
        """

        self.close()

    def close(self) -> None:
        """モデル、参照音源、一時ファイルを解放する。"""

        if self._model is not None:
            self._model.release()
            self._model = None
        if self._canceller is not None:
            self._canceller.close()
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None
        self._is_closed = True

    def separate(
        self,
        audio: Audio,
        sample_rate: int,
        *,
        should_match_input_format: bool = False,
    ) -> SeparationResult:
        """
        NumPy 波形から声を抽出し、モデルのサンプルレートとチャンネル数で返す。

        Args:
            audio (Audio): サンプル順の1次元か2次元の float32 波形
            sample_rate (int): 入力のサンプルレート
            should_match_input_format (bool): 入力と同じレートとチャンネル数へ変換するか (失われた情報は復元しない)

        Returns:
            SeparationResult: 抽出した波形と処理情報
        """

        # 分離モデルのファイル入力へ接続し、配列でもファイルと同じ処理経路を使う
        with AudioSource(audio, sample_rate), TemporaryDirectory(prefix='voisolate-array-') as temporary:
            input_path = Path(temporary) / 'input.wav'
            output_path = Path(temporary) / 'output.wav'
            sf.write(input_path, audio, sample_rate, subtype='FLOAT')
            result = self.separate_file(input_path, output_path, should_match_input_format=should_match_input_format)
            separated_audio = np.asarray(sf.read(output_path, dtype='float32', always_2d=True)[0], dtype=np.float32)
            result.audio = separated_audio
            if audio.ndim == 1 and should_match_input_format is True:
                result.audio = separated_audio[:, 0]
            result.output_path = None
            return result

    def separate_file(
        self,
        input_path: str | Path,
        output_path: str | Path,
        *,
        overwrite: bool = False,
        should_match_input_format: bool = False,
        intermediate_dir: str | Path | None = None,
    ) -> SeparationResult:
        """
        音声ファイルから声を抽出し、再生時間を保った float32 WAV を保存する。

        Args:
            input_path (str | Path): 処理対象の音声
            output_path (str | Path): 最終音声の保存先
            overwrite (bool): 既存の出力ファイルを置き換えるか
            should_match_input_format (bool): 入力と同じレートとチャンネル数へ変換するか (失われた情報は復元しない)
            intermediate_dir (str | Path | None): 指定したときだけ、参照減算後や1段目の分離後の音声を保存するディレクトリ

        Returns:
            SeparationResult: 保存先と処理情報
        """

        if self._is_closed is True:
            raise ValueError('Separator is closed.')
        started_at = time.perf_counter()
        input_path = Path(input_path).resolve()
        output_path = Path(output_path).resolve()
        protected_paths = (input_path, *self._reference_paths)
        self._validate_output(output_path, protected_paths, overwrite)
        intermediate_paths: dict[str, Path] = {}
        if intermediate_dir is not None:
            directory = Path(intermediate_dir).resolve()
            if self._canceller is not None:
                intermediate_paths['reference-cancelled'] = directory / 'reference-cancelled.wav'
            if self.mode == SeparationMode.SeparateAndDenoise:
                intermediate_paths['separate'] = directory / 'separated.wav'
            for path in intermediate_paths.values():
                self._validate_output(path, (*protected_paths, output_path), overwrite)
        # 音声形式を先に確かめ、元の再生時間を後段の変換まで引き継ぐ
        with AudioSource(input_path) as source:
            input_sample_rate, input_frames, input_channels = source.sample_rate, source.frames, source.channels
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix='.voisolate-', dir=output_path.parent) as temporary:
            working_dir = Path(temporary)
            model_input = input_path
            cancellation = None
            intermediate_audio: dict[str, Path] = {}
            if self._canceller is not None:
                model_input = working_dir / 'reference-cancelled.wav'
                cancellation = self._canceller.cancel_file(input_path, model_input)
                # 一時ファイルへの参照を処理記録へ残さず、実際に保存した場合だけ保存先を記録する
                cancellation.output_path = intermediate_paths.get('reference-cancelled')
                intermediate_audio['reference-cancelled'] = model_input
            final_path = model_input
            # 2段処理では1段目で音源を分け、残ったかぶりと雑音を2段目で除去する
            for model_mode in MODELS_BY_MODE[self.mode]:
                model = self._get_model(model_mode)
                model_input = final_path
                final_path = working_dir / f'{model_mode}.wav'
                model.separate_file(model_input, final_path)
                intermediate_audio[model_mode] = final_path
            if should_match_input_format is True:
                converted_path = working_dir / 'matched.wav'
                # FFmpeg の変換と長さ調整を使い、端数も入力と同じサンプル数へそろえる
                subprocess.run(
                    [
                        'ffmpeg',
                        '-v',
                        'error',
                        '-nostdin',
                        '-n',
                        '-i',
                        str(final_path),
                        '-af',
                        f'aresample={input_sample_rate}:resampler=soxr:precision=28,'
                        f'apad=whole_len={input_frames},atrim=end_sample={input_frames}',
                        '-ac',
                        str(input_channels),
                        '-c:a',
                        'pcm_f32le',
                        str(converted_path),
                    ],
                    capture_output=True,
                    check=True,
                )
                final_path = converted_path
            # 全長をまとめて読み込まず、保存結果のピークと形状を確認する
            output_peak = 0.0
            with AudioSource(final_path) as final_audio:
                for first in range(0, final_audio.frames, final_audio.sample_rate * 30):
                    chunk = final_audio.read(first, min(final_audio.frames, first + final_audio.sample_rate * 30))
                    output_peak = max(output_peak, float(np.max(np.abs(chunk))))
                result = SeparationResult(
                    mode=self.mode,
                    model_names=self.get_model_names(self.mode),
                    input_sample_rate=input_sample_rate,
                    input_channels=input_channels,
                    sample_rate=final_audio.sample_rate,
                    frames=final_audio.frames,
                    channels=final_audio.channels,
                    output_peak=output_peak,
                    elapsed_seconds=time.perf_counter() - started_at,
                    cancellation=cancellation,
                    output_path=output_path,
                )
            for stage, intermediate_path in intermediate_paths.items():
                intermediate_path.parent.mkdir(parents=True, exist_ok=True)
                # 中間音声の保存先が別のファイルシステムでも、同じ保存先内で完成させて反映する
                with TemporaryDirectory(prefix='.voisolate-', dir=intermediate_path.parent) as intermediate_temporary:
                    completed_path = Path(intermediate_temporary) / intermediate_path.name
                    shutil.copyfile(intermediate_audio[stage], completed_path)
                    AudioOutput.publish(completed_path, intermediate_path, overwrite=overwrite)
            AudioOutput.publish(final_path, output_path, overwrite=overwrite)
            return result

    def _get_model(self, mode: RoformerMode) -> RoformerSeparator:
        """
        必要なモデルを読み込み、同じモデルを使う次の入力へ再利用する。

        Args:
            mode (RoformerMode): 単一モデルの処理方式

        Returns:
            RoformerSeparator: 推論に使えるモデル
        """

        # 大型モデルは同時に1つだけ保持し、GPU メモリを推論中のモデルへ割り当てる
        if self._model is not None and self._model.mode != mode:
            self._model.release()
            self._model = None
        if self._temporary is None:
            self._temporary = TemporaryDirectory(prefix='voisolate-model-')
        if self._model is None:
            self._model = RoformerSeparator(mode, Path(self._temporary.name))
        return self._model

    @staticmethod
    def get_model_names(mode: SeparationMode | str) -> tuple[str, ...]:
        """
        モデルを読み込まずに、処理順のモデル名を返す。

        Args:
            mode (SeparationMode | str): 処理方式

        Returns:
            tuple[str, ...]: 処理に使うモデルのファイル名
        """

        return tuple(ROFORMER_MODE_CONFIGS[item].model_name for item in MODELS_BY_MODE[SeparationMode(mode)])

    @staticmethod
    def _validate_output(output_path: Path, protected_paths: Sequence[Path], overwrite: bool) -> None:
        """
        入力と参照を保護し、出力形式と上書き指定を確認する。

        Args:
            output_path (Path): 保存先
            protected_paths (Sequence[Path]): 書き換えてはいけない入力と参照
            overwrite (bool): 既存の出力ファイルを置き換えるか
        """

        if output_path in protected_paths or (
            output_path.exists() and any(path.exists() and output_path.samefile(path) for path in protected_paths)
        ):
            raise ValueError('Output must differ from the input and reference files.')
        if output_path.suffix.lower() != '.wav':
            raise ValueError('Output must use the .wav extension for float32 WAV audio.')
        if output_path.exists() and overwrite is False:
            raise FileExistsError(output_path)


def separate(
    audio: Audio,
    sample_rate: int,
    *,
    mode: SeparationMode | str = SeparationMode.SeparateAndDenoise,
    references: Sequence[str | Path | ReferenceTracks] = (),
    is_aggressive: bool = False,
    should_match_input_format: bool = False,
) -> SeparationResult:
    """
    NumPy 波形から声を抽出し、モデルと参照音源を解放して結果を返す。

    Args:
        audio (Audio): サンプル順の float32 波形
        sample_rate (int): 入力のサンプルレート
        mode (SeparationMode | str): 声の抽出方式
        references (Sequence[str | Path | ReferenceTracks]): 入力に混ざる曲や BGM の参照音源
        is_aggressive (bool): 参照減算で、残す声への影響を許容して除去を優先するか
        should_match_input_format (bool): 入力と同じレートとチャンネル数へ変換するか

    Returns:
        SeparationResult: 抽出した波形と処理情報
    """

    with Separator(mode=mode, references=references, is_aggressive=is_aggressive) as separator:
        return separator.separate(audio, sample_rate, should_match_input_format=should_match_input_format)


def separate_file(
    input_path: str | Path,
    output_path: str | Path,
    *,
    mode: SeparationMode | str = SeparationMode.SeparateAndDenoise,
    references: Sequence[str | Path | ReferenceTracks] = (),
    is_aggressive: bool = False,
    overwrite: bool = False,
    should_match_input_format: bool = False,
    intermediate_dir: str | Path | None = None,
) -> SeparationResult:
    """
    音声ファイルから声を抽出し、最終音声と処理情報を返す。

    Args:
        input_path (str | Path): 処理対象の音声
        output_path (str | Path): 最終音声を保存する WAV
        mode (SeparationMode | str): 声の抽出方式
        references (Sequence[str | Path | ReferenceTracks]): 入力に混ざる曲や BGM の参照音源
        is_aggressive (bool): 参照減算で、残す声への影響を許容して除去を優先するか
        overwrite (bool): 既存の出力ファイルを置き換えるか
        should_match_input_format (bool): 入力と同じレートとチャンネル数へ変換するか
        intermediate_dir (str | Path | None): 指定したときだけ中間音声も保存するディレクトリ

    Returns:
        SeparationResult: 保存先と処理情報
    """

    with Separator(mode=mode, references=references, is_aggressive=is_aggressive) as separator:
        return separator.separate_file(
            input_path,
            output_path,
            overwrite=overwrite,
            should_match_input_format=should_match_input_format,
            intermediate_dir=intermediate_dir,
        )

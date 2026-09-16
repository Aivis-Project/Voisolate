"""Voisolate の短尺保存と、既存の音声分離器によるパディングを分けて検証する。"""

import argparse
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast
from unittest.mock import patch

import numpy as np
import soundfile as sf

from evaluation.separator import SeparationEvaluation
from voisolate import cancel_file
from voisolate.roformer import RoformerSeparator


class ShortInputEvaluation:
    """
    短尺の float32 波形が、保存と後段処理のどこで変化するかを記録する。
    """

    @staticmethod
    def run(output_root: Path) -> None:
        """
        端数と1.0を超えるピークを持つ短尺音声を、通常の API で処理する。

        Args:
            output_root (Path): 試験入力、出力、パディングの観測結果の保存先
        """

        output_root.mkdir(parents=True, exist_ok=True)
        requests: list[dict[str, str]] = []
        observations: list[dict[str, Any]] = []
        # 非公開メソッドを観測する評価なので、既知の _prepare_short_input を名前で取得して差し替える
        ## RoformerSeparator が定義する Path 入出力のメソッドを使い、パディング前後の保存形式を記録する
        original_prepare = cast(
            Callable[[RoformerSeparator, Path], Path], getattr(RoformerSeparator, '_prepare_short_input')
        )
        for sample_rate in (44100, 48000):
            time_axis = np.arange(sample_rate + 1) / sample_rate
            audio = np.stack(
                (
                    np.sin(2 * np.pi * 731 * time_axis) + 0.2 * np.sin(2 * np.pi * 19000 * time_axis),
                    np.sin(2 * np.pi * 1131 * time_axis) + 0.2 * np.sin(2 * np.pi * 17100 * time_axis),
                ),
                axis=1,
            ).astype(np.float32)
            audio *= np.float32(1.23 / np.max(np.abs(audio)))
            source_path = output_root / f'input-{sample_rate}.wav'
            if source_path.exists():
                raise FileExistsError(source_path)
            sf.write(source_path, audio, sample_rate, subtype='FLOAT')
            output_path = output_root / f'cancelled-{sample_rate}.wav'
            result = cancel_file(source_path, output_path)
            preserved, preserved_rate = sf.read(output_path, dtype='float32', always_2d=True)
            np.testing.assert_array_equal(preserved, audio)
            if preserved_rate != sample_rate or len(preserved) != len(audio):
                raise AssertionError('Short Voisolate output changed the sample layout.')
            output_path.with_suffix('.json').write_text(json.dumps(result.metadata(), indent=2) + '\n')
            requests.append({'input': str(output_path), 'output': str(output_root / f'bb7-{sample_rate}.wav')})

        def observe_prepare(separator: RoformerSeparator, source_path: Path) -> Path:
            """
            実際のパディングを実行し、保存形式と先頭区間の変化を記録する。

            Args:
                separator (RoformerSeparator): 現在使っている音声分離器
                source_path (Path): 分離器へ渡す短尺 WAV

            Returns:
                Path: 元の処理が返したパディング済み入力
            """

            prepared = original_prepare(separator, source_path)
            original, sample_rate = sf.read(source_path, dtype='float32', always_2d=True)
            padded_info = sf.info(prepared)
            padded, _ = sf.read(prepared, frames=len(original), dtype='float32', always_2d=True)
            observations.append(
                {
                    'input': str(source_path),
                    'input_sample_rate': sample_rate,
                    'input_frames': len(original),
                    'input_peak': float(np.max(np.abs(original))),
                    'padded_sample_rate': padded_info.samplerate,
                    'padded_frames': padded_info.frames,
                    'padded_subtype': padded_info.subtype,
                    'padded_original_region_peak': float(np.max(np.abs(padded))),
                    'original_samples_outside_pcm16_range': int(np.count_nonzero((original < -1) | (original >= 1))),
                    'maximum_sample_change': float(np.max(np.abs(padded - original))),
                }
            )
            return prepared

        request_path = output_root / 'separation-requests.json'
        request_path.write_text(json.dumps(requests, indent=2) + '\n')
        with patch.object(RoformerSeparator, '_prepare_short_input', observe_prepare):
            SeparationEvaluation.run(request_path)
        (output_root / 'report.json').write_text(json.dumps(observations, indent=2) + '\n')
        print(json.dumps(observations, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    ShortInputEvaluation.run(arguments.output)

"""基準となる音声分離器をその環境で実行し、一様なゲインを記録する。"""

import argparse
import importlib.metadata
import inspect
import json
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch

import audio_separator.separator as separation_module
import numpy as np
import soundfile as sf
from enum import StrEnum


class SourceAudioProcessing(StrEnum):
    General = 'general'
    Denoise = 'denoise'
from audio_separator.separator.uvr_lib_v5 import spec_utils

from voisolate.audio import AudioSource


class SeparationEvaluation:
    """
    既存の分離設定を維持したまま、評価用に正規化と実行条件を記録する。
    """

    @staticmethod
    def run(request_path: Path) -> None:
        """
        入力と出力の組をまとめて処理し、モデルを実行中に共有する。

        Args:
            request_path (Path): input と output を持つ項目の配列を保存した JSON
        """

        requests: list[dict[str, str]] = json.loads(request_path.read_text())
        if len(requests) == 0:
            raise ValueError('At least one separation request is required.')
        output_directory = Path(requests[0]['output']).parent
        original_normalize = spec_utils.normalize
        normalizations: list[dict[str, Any]] = []

        def record_normalize(
            wave: np.ndarray[Any, Any], max_peak: float = 1.0, min_peak: float | None = None
        ) -> np.ndarray[Any, Any]:
            """
            元の正規化を実行し、その前後のピーク比を記録する。

            Args:
                wave (np.ndarray[Any, Any]): 正規化対象の波形
                max_peak (float): 元の呼び出しで指定された最大ピーク
                min_peak (float | None): 元の呼び出しで指定された最小ピーク

            Returns:
                np.ndarray[Any, Any]: 元の正規化関数が返した波形
            """

            # normalize() は入力を直接変更するため、呼び出す前にピークを取得する
            peak_before = float(np.max(np.abs(wave)))
            frame = inspect.currentframe()
            caller = frame.f_back.f_code.co_name if frame is not None and frame.f_back is not None else 'unknown'
            # フレームからこの関数自身への循環参照を解き、大きな波形を次の処理まで保持しない
            del frame
            normalized = original_normalize(wave=wave, max_peak=max_peak, min_peak=min_peak)
            peak_after = float(np.max(np.abs(normalized)))
            normalizations.append(
                {
                    'caller': caller,
                    'peak_before': peak_before,
                    'peak_after': peak_after,
                    'gain': peak_after / peak_before if peak_before > 0 else 1.0,
                }
            )
            return normalized

        # 評価中に使った依存と実装の所在を記録し、異なる環境の出力を識別する
        module_path = Path(separation_module.__file__).resolve()
        repository = module_path.parents[2]
        revision = subprocess.run(
            ['git', '-C', str(repository), 'rev-parse', 'HEAD'],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        versions = {
            name: importlib.metadata.version(name) for name in ('audio-separator', 'torch', 'numpy', 'soundfile')
        }
        with separation_module.Separator(output_dir=str(output_directory)) as separator:
            for request in requests:
                source_path = Path(request['input'])
                output_path = Path(request['output'])
                metadata_path = output_path.with_suffix('.json')
                if output_path.exists() and metadata_path.exists():
                    print(f'Already processed: {output_path.name}', flush=True)
                    continue
                if output_path.exists() or metadata_path.exists():
                    raise FileExistsError(f'Incomplete existing output requires inspection: {output_path}')
                normalizations.clear()
                started_at = time.perf_counter()
                # 分離器が直接読めない圧縮形式も、元のレートとチャンネルの float32 WAV へそろえる
                ## この段階では正規化もサンプルレート変換も行わず、以降は通常の分離経路へ渡す
                with TemporaryDirectory(prefix='voisolate-separation-input-') as temporary:
                    separation_input = source_path
                    if source_path.suffix.lower() != '.wav':
                        separation_input = Path(temporary) / 'input.wav'
                        with (
                            AudioSource(source_path) as source,
                            sf.SoundFile(
                                separation_input,
                                mode='w',
                                samplerate=source.sample_rate,
                                channels=source.channels,
                                subtype='FLOAT',
                            ) as decoded,
                        ):
                            for start in range(0, source.frames, source.sample_rate * 30):
                                decoded.write(source.read(start, min(source.frames, start + source.sample_rate * 30)))
                    with patch.object(spec_utils, 'normalize', record_normalize):
                        separator.separate(separation_input, output_path)
                elapsed = time.perf_counter() - started_at
                # 単一の声ステムでは、入力と書き出しの2回だけが同じ信号経路へ掛かる
                callers = [item['caller'] for item in normalizations]
                if callers != ['separate', 'write_audio_soundfile']:
                    raise RuntimeError(f'Normalization path changed; inspect gains before evaluation: {callers}')
                total_gain = float(np.prod([item['gain'] for item in normalizations]))
                info = sf.info(output_path)
                report = {
                    'input': str(source_path),
                    'output': str(output_path),
                    'builder_revision': revision,
                    'separator_module': str(module_path),
                    'versions': versions,
                    'model': separator.config.model_name,
                    'normalizations': normalizations,
                    'total_gain': total_gain,
                    'gain_db': float(20 * np.log10(total_gain)),
                    'sample_rate': info.samplerate,
                    'frames': info.frames,
                    'subtype': info.subtype,
                    'elapsed_seconds': elapsed,
                }
                metadata_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
                print(
                    f'Processed: {output_path.name}, {elapsed:.1f}s, normalization {report["gain_db"]:+.3f}dB',
                    flush=True,
                )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('requests', type=Path)
    arguments = parser.parse_args()
    SeparationEvaluation.run(arguments.requests)

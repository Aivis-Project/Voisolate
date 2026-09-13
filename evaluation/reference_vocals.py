"""正解ステムがない実曲から、残留の射影に使う声の推定ステムを準備する。"""

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from evaluation.scenes import SceneBuilder


class ReferenceVocals:
    """
    実曲の分離リクエストと、合成シーンに対応した声の推定成分を作る。
    """

    @staticmethod
    def prepare(inventory_path: Path, output_root: Path) -> None:
        """
        歌入り楽曲と確認済みコーラスの、分離前の float32 WAV を保存する。

        Args:
            inventory_path (Path): 評価音源の台帳
            output_root (Path): 声ステムの準備先
        """

        inventory = json.loads(inventory_path.read_text())
        references = [
            item for item in inventory['references'] if item['kind'] == 'Musics' or item['chorus'] == 'confirmed'
        ]
        # 保存名が衝突すると別曲の分離結果を共有してしまうため、書き出す前に台帳を確認する
        names = [Path(item['path']).stem for item in references]
        if len(names) != len(set(names)):
            raise ValueError('Reference stems must have unique names in the evaluation inventory.')
        requests: list[dict[str, str]] = []
        paths: dict[str, str] = {}
        for item in references:
            original = Path(item['path'])
            directory = output_root / original.stem
            directory.mkdir(parents=True, exist_ok=True)
            input_path = directory / 'input.wav'
            output_path = directory / 'vocals.wav'
            if input_path.exists() is False:
                audio, sample_rate = sf.read(original, dtype='float32', always_2d=True)
                sf.write(input_path, audio, sample_rate, subtype='FLOAT')
            requests.append({'input': str(input_path), 'output': str(output_path)})
            paths[str(original)] = str(output_path)
        (output_root / 'index.json').write_text(json.dumps(paths, ensure_ascii=False, indent=2) + '\n')
        (output_root / 'requests.json').write_text(json.dumps(requests, ensure_ascii=False, indent=2) + '\n')
        print(f'Prepared vocal separation for {len(requests)} references.')

    @staticmethod
    def assemble(scenes_path: Path, index_path: Path) -> None:
        """
        分離した参照の声を、合成シーンと同じ位置と音量へ変換する。

        Args:
            scenes_path (Path): 評価シーンの一覧
            index_path (Path): 元の参照と分離ステムの対応表
        """

        scenes = json.loads(scenes_path.read_text())
        paths = json.loads(index_path.read_text())
        for scene in scenes:
            if scene['has_true_reference_vocals']:
                continue
            sample_rate = scene['sample_rate']
            path = Path(paths[scene['reference_path']])
            gain = json.loads(path.with_suffix('.json').read_text())['total_gain']
            vocal = (
                SceneBuilder.read(path, sample_rate, scene['reference_offset_seconds'], SceneBuilder.DURATION) / gain
            )
            length = SceneBuilder.DURATION * sample_rate
            vocal = np.tile(vocal, (int(np.ceil(length / len(vocal))), 1))[:length]
            # シーンへ実際に掛けた編集だけを再現し、声の推定ステムを正解成分とは区別する
            time_axis = np.arange(length) / sample_rate
            envelope = np.interp(time_axis, [0, 1, 10, 12, 20, 22, 35, 36], [0, 1, 1, 0.35, 0.35, 1, 1, 0])
            vocal *= envelope[:, None]
            if scene['channel_edit'] == 0:
                vocal[:] = np.mean(vocal, axis=1, keepdims=True)
            elif scene['channel_edit'] == 1:
                vocal[:, 1] *= 0.55
            vocal *= scene['background_gain'] * scene['common_gain']
            output_path = Path(scene['directory']) / 'estimated_reference_vocals.wav'
            sf.write(output_path, vocal, sample_rate, subtype='FLOAT')
        print('Aligned estimated vocal components with their evaluation scenes.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    prepare = commands.add_parser('prepare')
    prepare.add_argument('--inventory', type=Path, required=True)
    prepare.add_argument('--output', type=Path, required=True)
    assemble = commands.add_parser('assemble')
    assemble.add_argument('--scenes', type=Path, required=True)
    assemble.add_argument('--index', type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == 'prepare':
        ReferenceVocals.prepare(arguments.inventory, arguments.output)
    else:
        ReferenceVocals.assemble(arguments.scenes, arguments.index)

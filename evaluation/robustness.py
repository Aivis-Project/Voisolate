"""時間編集、誤参照、追加話者の条件で、減算の限界と声の保存を確認する。"""

import argparse
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from evaluation.metrics import AudioMetrics
from evaluation.report import EvaluationReport
from evaluation.scenes import SceneBuilder
from voisolate import Canceller


class RobustnessEvaluation:
    """
    既存の清浄音声を共有する対照を作り、候補間で同じ条件を測定する。
    """

    @staticmethod
    def build(scenes_path: Path, output_root: Path) -> None:
        """
        主要評価と同じ話者から、原因を分けた追加シーンを作る。

        Args:
            scenes_path (Path): 正解ステム付きの主要評価シーン一覧
            output_root (Path): 追加シーンの保存先
        """

        base_scenes = json.loads(scenes_path.read_text())
        records: list[dict[str, Any]] = []
        requests: list[dict[str, str]] = []
        output_root.mkdir(parents=True, exist_ok=True)
        for split in ('development', 'held_out'):
            selected = [
                scene
                for scene in base_scenes
                if scene['split'] == split and scene['condition'] == 'musdb' and scene['has_effect'] is False
            ][:4]
            for index, scene in enumerate(selected):
                directory = Path(scene['directory'])
                sample_rate = scene['sample_rate']
                clean, _ = sf.read(directory / 'clean.wav', dtype='float32', always_2d=True)
                background, _ = sf.read(directory / 'background.wav', dtype='float32', always_2d=True)
                vocals, _ = sf.read(directory / 'reference_component.wav', dtype='float32', always_2d=True)
                other_scene = selected[(index + 1) % len(selected)]
                other_voice = SceneBuilder.read(Path(other_scene['directory']) / 'clean.wav', sample_rate)
                other_voice = other_voice[: len(clean)]
                # 追加話者条件の効果音には同じ場面に対応するデータを使い、混合波形からの差分推定を避ける
                effect_scene = next(item for item in base_scenes if item['name'] == scene['name'] + '-effects')
                effect = SceneBuilder.read(Path(effect_scene['effect']['path']), sample_rate)
                effect = np.tile(effect, (int(np.ceil(len(clean) / len(effect))), 1))[: len(clean)]
                active = AudioMetrics.active_samples(clean.astype(np.float32), sample_rate)
                effect *= float(
                    np.sqrt(np.mean(clean[active].astype(np.float64) ** 2))
                    / max(np.sqrt(np.mean(effect[active].astype(np.float64) ** 2)), 1e-12)
                )
                conditions = (
                    'aligned',
                    'drift_minus_0.1_percent',
                    'drift_plus_0.1_percent',
                    'cuts_and_loop',
                    'strong_compressor',
                    'additional_speaker',
                    'wrong_reference',
                    'no_reference',
                    'voice_without_matching_reference',
                )
                for condition in conditions:
                    name = f'{split}-{condition}-{index:02d}'
                    target_directory = output_root / name
                    target_directory.mkdir()
                    reference_path = Path(scene['reference_path'])
                    current_background = background.copy()
                    reference_vocals = vocals.copy()
                    ratio = 1.0
                    if condition.startswith('drift_'):
                        ratio = 0.999 if 'minus' in condition else 1.001
                        # 主声の配置を固定し、参照成分だけの時間の進み方を変える
                        for array in (current_background, reference_vocals):
                            warped = soxr.resample(array, sample_rate * ratio, sample_rate, quality='HQ')
                            array[:] = 0
                            count = min(len(array), len(warped))
                            array[:count] = warped[:count]
                    elif condition == 'cuts_and_loop':
                        width = sample_rate * 12
                        for array in (current_background, reference_vocals):
                            original = array.copy()
                            array[:width] = original[width : width * 2]
                            array[width : width * 2] = original[:width]
                            array[width * 2 :] = original[width : width * 2]
                    elif condition == 'additional_speaker':
                        # 参照音声側にだけ別話者を含め、追加された主音声を正解として残す
                        current_background += other_voice + effect
                        reference_vocals += other_voice
                        reference_path = target_directory / 'reference.wav'
                        sf.write(reference_path, current_background, sample_rate, subtype='FLOAT')
                    elif condition == 'wrong_reference':
                        reference_path = Path(other_scene['reference_path'])
                    elif condition == 'voice_without_matching_reference':
                        current_background[:] = 0
                        reference_vocals[:] = 0
                    mixture = clean + current_background
                    if condition == 'strong_compressor':
                        # 全混合音に非線形処理を掛け、線形減算で再現できない限界を分けて記録する
                        mixture = (np.tanh(mixture * 6) / 6).astype(np.float32)
                    output_arrays = {
                        'input': SceneBuilder.encode(mixture, sample_rate, scene['codec']),
                        'clean': clean,
                        'reference_component': reference_vocals,
                    }
                    for label, audio in output_arrays.items():
                        sf.write(target_directory / f'{label}.wav', audio, sample_rate, subtype='FLOAT')
                    record = {
                        'name': name,
                        'split': split,
                        'condition': condition,
                        'directory': str(target_directory),
                        'sample_rate': sample_rate,
                        'codec': scene['codec'],
                        'rate_ratio': ratio,
                        'references': [] if condition == 'no_reference' else [str(reference_path)],
                        'utterances': scene['utterances'],
                        'speaker_id': scene['speaker_id'],
                        'other_speaker_id': other_scene['speaker_id'],
                        'voice_to_bgm_db': scene['voice_to_bgm_db'],
                    }
                    records.append(record)
                    requests.append(
                        {'input': str(target_directory / 'input.wav'), 'output': str(target_directory / 'bb7.wav')}
                    )
        (output_root / 'scenes.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
        (output_root / 'separation-requests.json').write_text(json.dumps(requests, ensure_ascii=False, indent=2) + '\n')
        print(f'Built {len(records)} robustness scenes.', flush=True)

    @staticmethod
    def build_alternate_voices(scenes_path: Path, output_root: Path) -> None:
        """
        同じ伴奏と別の主声を、主要評価の全音量条件で確認できる配置へまとめる。

        Args:
            scenes_path (Path): 正解の楽器ステムから作った歌なし対を含む主要シーン一覧
            output_root (Path): 別歌唱を模した対照の保存先
        """

        scenes = json.loads(scenes_path.read_text())
        records: list[dict[str, Any]] = []
        output_root.mkdir(parents=True, exist_ok=True)
        for scene in scenes:
            if scene['condition'] != 'musdb' or scene['has_effect'] is True:
                continue
            name = scene['name'].replace('-musdb-', '-different_voice_same_accompaniment-')
            source_directory = Path(scene['directory'])
            directory = output_root / name
            directory.mkdir()
            # 既存の正解付き対と分離結果を共有し、再圧縮や一様ゲインの差を生じさせない
            for source, target in (
                ('without_reference_vocals.wav', 'input.wav'),
                ('without_reference_vocals_bb7.wav', 'bb7.wav'),
                ('without_reference_vocals_bb7.json', 'bb7.json'),
                ('clean.wav', 'clean.wav'),
            ):
                os.link(source_directory / source, directory / target)
            clean, sample_rate = sf.read(directory / 'clean.wav', dtype='float32', always_2d=True)
            sf.write(directory / 'reference_component.wav', np.zeros_like(clean), sample_rate, subtype='FLOAT')
            records.append(
                {
                    **scene,
                    'name': name,
                    'condition': 'different_voice_same_accompaniment',
                    'directory': str(directory),
                    'references': [scene['reference_path']],
                    'input': str(directory / 'input.wav'),
                }
            )
        (output_root / 'scenes.json').write_text(json.dumps(records, ensure_ascii=False, indent=2) + '\n')
        print(f'Prepared {len(records)} alternate-voice scenes.', flush=True)

    @staticmethod
    def cancel(scenes_path: Path, results_root: Path, split: str) -> None:
        """
        追加シーンを公開 API で処理し、同じ分離器へ渡すリクエストを作る。

        Args:
            scenes_path (Path): 追加シーン一覧
            results_root (Path): 候補の出力先
            split (str): 今回使う素材分割
        """

        scenes = [scene for scene in json.loads(scenes_path.read_text()) if scene['split'] == split]
        requests: list[dict[str, str]] = []
        for scene in scenes:
            directory = results_root / scene['name']
            directory.mkdir(parents=True, exist_ok=True)
            output_path = directory / 'cancelled.wav'
            with Canceller(scene['references']) as canceller:
                result = canceller.cancel_file(Path(scene['directory']) / 'input.wav', output_path)
            output_path.with_suffix('.json').write_text(
                json.dumps(result.metadata(), ensure_ascii=False, indent=2) + '\n'
            )
            requests.append({'input': str(output_path), 'output': str(directory / 'cancelled_bb7.wav')})
            print(f'{scene["name"]}: {sum(item.status == "applied" for item in result.regions)} windows', flush=True)
        (results_root / f'{split}-separation-requests.json').write_text(
            json.dumps(requests, ensure_ascii=False, indent=2) + '\n'
        )

    @staticmethod
    def measure(scenes_path: Path, results_root: Path, calibration_path: Path, split: str, output_path: Path) -> None:
        """
        清浄音声の保存と参照の適用範囲を、主要評価と同じ上限で記録する。

        Args:
            scenes_path (Path): 追加シーン一覧
            results_root (Path): 候補の出力先
            calibration_path (Path): 固定済みの品質上限
            split (str): 今回測定する分割
            output_path (Path): 測定結果の保存先
        """

        scenes = [scene for scene in json.loads(scenes_path.read_text()) if scene['split'] == split]
        calibration = json.loads(calibration_path.read_text())
        if calibration['revision'] != AudioMetrics.REVISION:
            raise ValueError('Calibration and metrics revisions differ.')
        rows: list[dict[str, Any]] = []
        safety_checks: list[dict[str, Any]] = []
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for scene in scenes:
            directory = Path(scene['directory'])
            sample_rate = 44100
            clean = EvaluationReport.load(directory / 'clean.wav', sample_rate)
            reference = EvaluationReport.load(directory / 'reference_component.wav', sample_rate)
            if scene['condition'] in ('wrong_reference', 'no_reference', 'voice_without_matching_reference'):
                original, original_rate = sf.read(directory / 'input.wav', dtype='float32', always_2d=True)
                cancelled, cancelled_rate = sf.read(
                    results_root / scene['name'] / 'cancelled.wav', dtype='float32', always_2d=True
                )
                safety_checks.append(
                    {
                        'scene': scene['name'],
                        'keeps_format': original_rate == cancelled_rate and original.shape == cancelled.shape,
                        'keeps_samples_exactly': bool(np.array_equal(original, cancelled)),
                        'maximum_sample_change': float(np.max(np.abs(original - cancelled))),
                    }
                )
            for label in ('input', 'bb7', 'cancelled', 'cancelled_bb7'):
                result_directory = results_root / scene['name'] if 'cancelled' in label else directory
                output = EvaluationReport.load(
                    result_directory / f'{label}.wav', sample_rate, correct_gain='bb7' in label
                )
                if len(output) < len(clean):
                    raise ValueError(f'Evaluation output lost samples: {result_directory}/{label}.wav')
                for index, utterance in enumerate(scene['utterances']):
                    start = round(utterance['start'] * sample_rate / scene['sample_rate'])
                    stop = round(utterance['stop'] * sample_rate / scene['sample_rate'])
                    metrics = AudioMetrics.measure(
                        clean[start:stop], output[start:stop], sample_rate, reference[start:stop]
                    )
                    row = {
                        'scene': scene['name'],
                        'condition': scene['condition'],
                        'utterance': index,
                        'label': label,
                        'metrics': metrics,
                        'is_pass': AudioMetrics.passes(metrics, calibration['thresholds']),
                    }
                    rows.append(row)
                    grouped[f'{scene["condition"]}/{label}'].append(row)
        summary = {
            name: {
                'count': len(items),
                'pass_rate': float(np.mean([item['is_pass'] for item in items])),
                'full_error_median_db': float(np.median([item['metrics']['full_error_db'] for item in items])),
            }
            for name, items in grouped.items()
        }
        output_path.write_text(
            json.dumps(
                {
                    'evaluation_revision': AudioMetrics.REVISION,
                    'summary': summary,
                    'safety_checks': safety_checks,
                    'measurements': rows,
                },
                ensure_ascii=False,
                indent=2,
            )
            + '\n'
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('build', 'build-alternate-voices', 'cancel', 'measure'))
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--split', choices=('development', 'held_out'), default='development')
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--output', type=Path)
    arguments = parser.parse_args()
    if arguments.command == 'build':
        RobustnessEvaluation.build(arguments.scenes, arguments.results)
    elif arguments.command == 'build-alternate-voices':
        RobustnessEvaluation.build_alternate_voices(arguments.scenes, arguments.results)
    elif arguments.command == 'cancel':
        RobustnessEvaluation.cancel(arguments.scenes, arguments.results, arguments.split)
    else:
        if arguments.calibration is None or arguments.output is None:
            parser.error('measure requires --calibration and --output')
        RobustnessEvaluation.measure(
            arguments.scenes, arguments.results, arguments.calibration, arguments.split, arguments.output
        )

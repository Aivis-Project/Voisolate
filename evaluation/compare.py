"""固定したシーンを処理し、候補に依存しない判定規則で比較する。"""

import argparse
import json
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.metrics import AudioMetrics
from evaluation.report import EvaluationReport
from voisolate import Canceller
from voisolate.canceller import ALGORITHM_REVISION


class CandidateComparison:
    """
    合成シーンの減算、分離リクエストの準備、発話別の比較集計を行う。
    """

    @staticmethod
    def cancel(scenes_path: Path, results_root: Path, split: str, filter_taps: int) -> None:
        """
        清浄な対照と同じ条件で候補を実行し、分離器へ渡す音声を保存する。

        Args:
            scenes_path (Path): 固定したシーン一覧
            results_root (Path): この候補の出力先
            split (str): development または held_out
            filter_taps (int): 参照位置の配合を推定する区間長の基準サンプル数
        """

        scenes = [scene for scene in json.loads(scenes_path.read_text()) if scene['split'] == split]
        results_root.mkdir(parents=True, exist_ok=True)
        requests: list[dict[str, str]] = []
        with ExitStack() as stack:
            cancellers: dict[str, Canceller] = {}
            for scene in scenes:
                directory = results_root / scene['name']
                directory.mkdir(exist_ok=True)
                routes = [('input', 'cancelled', scene['reference_path'])]
                if scene['condition'] == 'musdb':
                    routes.append(
                        (
                            'without_reference_vocals',
                            'without_reference_vocals_cancelled',
                            scene['instrumental_reference_path'],
                        )
                    )
                for source_name, output_name, reference in routes:
                    if reference not in cancellers:
                        cancellers[reference] = stack.enter_context(Canceller([reference], filter_taps=filter_taps))
                    input_path = Path(scene['directory']) / f'{source_name}.wav'
                    output_path = directory / f'{output_name}.wav'
                    metadata_path = output_path.with_suffix('.json')
                    # 完了済みの同じ条件は再利用し、不完全な出力は失敗として明示する
                    if output_path.exists() and metadata_path.exists():
                        metadata = json.loads(metadata_path.read_text())
                        if (
                            metadata['filter_taps'] != filter_taps
                            or metadata['algorithm_revision'] != ALGORITHM_REVISION
                            or metadata['evaluation_revision'] != AudioMetrics.REVISION
                        ):
                            raise ValueError(
                                f'Existing result used a different configuration or revision: {metadata_path}'
                            )
                    elif output_path.exists() or metadata_path.exists():
                        raise FileExistsError(f'Inspect incomplete candidate output: {output_path}')
                    else:
                        result = cancellers[reference].cancel_file(input_path, output_path)
                        metadata = result.metadata()
                        metadata['evaluation_revision'] = AudioMetrics.REVISION
                        metadata['references'] = [reference]
                        metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
                        applied = sum(region.status == 'applied' for region in result.regions)
                        print(
                            f'{scene["name"]}/{output_name}: {applied}/{len(result.regions)} windows, {result.elapsed_seconds:.2f}s',
                            flush=True,
                        )
                    requests.append({'input': str(output_path), 'output': str(directory / f'{output_name}_bb7.wav')})
        (results_root / f'{split}-separation-requests.json').write_text(
            json.dumps(requests, ensure_ascii=False, indent=2) + '\n'
        )

    @staticmethod
    def measure(scenes_path: Path, results_root: Path, calibration_path: Path, split: str, output_path: Path) -> None:
        """
        4条件を同じ発話で比較し、品質の到達と相対改善を別々に記録する。

        Args:
            scenes_path (Path): 固定したシーン一覧
            results_root (Path): 候補の減算と分離の出力先
            calibration_path (Path): 歌なし基準から固定した評価上限
            split (str): 今回比較する素材分割
            output_path (Path): 発話別の測定値と条件別の集計を保存する JSON
        """

        calibration = json.loads(calibration_path.read_text())
        if calibration['revision'] != AudioMetrics.REVISION:
            raise ValueError('Calibration and evaluation code revisions differ.')
        limits = calibration['thresholds']
        labels = ('input', 'bb7', 'cancelled', 'cancelled_bb7')
        rows = EvaluationReport.measure_scenes(scenes_path, labels, results_root, split)
        paired: dict[tuple[str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
        groups: dict[tuple[str, bool], list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            row['is_passed'] = AudioMetrics.passes(row['metrics'], limits)
            row['failed_metrics'] = [
                key for key, upper in limits.items() if row['metrics'].get(key) is None or row['metrics'][key] > upper
            ]
            paired[(row['scene'], row['utterance'])][row['label']] = row
        for pair in paired.values():
            baseline = pair['bb7']
            candidate = pair['cancelled_bb7']
            baseline_metrics = baseline['metrics']
            candidate_metrics = candidate['metrics']
            detail: dict[str, Any] = {
                'scene': baseline['scene'],
                'utterance': baseline['utterance'],
                'reference_residual_improvement_db': baseline_metrics['reference_residual_db']
                - candidate_metrics['reference_residual_db'],
                'full_error_improvement_db': baseline_metrics['full_error_db'] - candidate_metrics['full_error_db'],
                'high_band_improvement_db': {
                    f'{lower}_{upper}': (
                        baseline_metrics[f'lsd_{lower}_{upper}_db'] - candidate_metrics[f'lsd_{lower}_{upper}_db']
                        if baseline_metrics[f'lsd_{lower}_{upper}_db'] is not None
                        and candidate_metrics[f'lsd_{lower}_{upper}_db'] is not None
                        else None
                    )
                    for lower, upper in ((4000, 8000), (8000, 16000))
                },
                'pass': {label: pair[label]['is_passed'] for label in labels},
                'input_sample_rate': baseline['input_sample_rate'],
                'failed_metrics': candidate['failed_metrics'],
            }
            if baseline['condition'] == 'musdb':
                # 同じ処理経路の対で差を取り、歌声の追加によるモデルの反応も含む符号付きの増分を残す
                extra_error: dict[str, float] = {}
                for label, counter_label in (
                    ('bb7', 'without_reference_vocals_bb7'),
                    ('cancelled_bb7', 'without_reference_vocals_cancelled_bb7'),
                ):
                    error = 10 ** (pair[label]['metrics']['full_error_db'] / 10)
                    counter_error = 10 ** (pair[counter_label]['metrics']['full_error_db'] / 10)
                    extra_error[label] = error - counter_error
                detail['vocal_added_error_ratio'] = extra_error
                detail['vocal_added_error_improvement_ratio'] = extra_error['bb7'] - extra_error['cancelled_bb7']
            if baseline['has_effect']:
                # BGM だけを外した対照との距離も残し、効果音がある条件での変化を区別する
                control = pair['without_bgm_bb7']['metrics']
                detail['distance_from_no_bgm_control_db'] = {
                    label: {
                        f'{lower}_{upper}': (
                            pair[label]['metrics'][f'lsd_{lower}_{upper}_db'] - control[f'lsd_{lower}_{upper}_db']
                            if pair[label]['metrics'][f'lsd_{lower}_{upper}_db'] is not None
                            and control[f'lsd_{lower}_{upper}_db'] is not None
                            else None
                        )
                        for lower, upper in ((4000, 8000), (8000, 16000))
                    }
                    for label in ('bb7', 'cancelled_bb7')
                }
            groups[(baseline['condition'], baseline['has_effect'])].append(detail)

        summary: list[dict[str, Any]] = []
        target_rate = calibration['baseline_pass_rates'][split] * 0.9
        for (condition, has_effect), details in groups.items():
            pass_rates = {label: float(np.mean([detail['pass'][label] for detail in details])) for label in labels}
            residual_improvement = float(np.median([detail['reference_residual_improvement_db'] for detail in details]))
            error_improvement = float(np.median([detail['full_error_improvement_db'] for detail in details]))
            extra_improvement = (
                float(np.median([detail['vocal_added_error_improvement_ratio'] for detail in details]))
                if condition == 'musdb'
                else None
            )
            # 正解に対象帯域がない発話は差を定義できないため、測定可能な発話だけを集計する
            band_improvement: dict[str, float | None] = {}
            for band in ('4000_8000', '8000_16000'):
                values = [detail['high_band_improvement_db'][band] for detail in details]
                values = [value for value in values if value is not None]
                band_improvement[band] = float(np.median(values)) if values else None
            has_residual_improvement = residual_improvement > 0 and error_improvement > 0
            if extra_improvement is not None:
                has_residual_improvement = has_residual_improvement and extra_improvement > 0
            failures_by_scene: dict[str, int] = defaultdict(int)
            for detail in details:
                if detail['pass']['cancelled_bb7'] is False:
                    failures_by_scene[detail['scene']] += 1
            summary.append(
                {
                    'condition': condition,
                    'has_effect': has_effect,
                    'utterance_count': len(details),
                    'pass_rates': pass_rates,
                    'required_pass_rate': target_rate,
                    'reference_residual_improvement_median_db': residual_improvement,
                    'full_error_improvement_median_db': error_improvement,
                    'vocal_added_error_improvement_median_ratio': extra_improvement,
                    'high_band_improvement_median_db': band_improvement,
                    'has_high_band_improvement_with_effects': has_effect
                    and all(value is not None and value > 0 for value in band_improvement.values()),
                    'has_residual_improvement': has_residual_improvement,
                    'has_quality_recovery': pass_rates['cancelled_bb7'] >= target_rate,
                    'has_better_pass_rate': pass_rates['cancelled_bb7'] > pass_rates['bb7'],
                    'meets_condition_criteria': has_residual_improvement
                    and pass_rates['cancelled_bb7'] >= target_rate
                    and pass_rates['cancelled_bb7'] > pass_rates['bb7'],
                    'failed_utterances_by_scene': dict(failures_by_scene),
                    'paired_measurements': details,
                }
            )
        # 誤参照と別テイクの声の保存は、実素材と独立した対照で確認してから最終採用を判断する
        report = {
            'evaluation_revision': AudioMetrics.REVISION,
            'split': split,
            'calibration': str(calibration_path),
            'results_root': str(results_root),
            'requires_reference_safety_checks': True,
            'summary': summary,
            'measurements': rows,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(
            json.dumps(
                [{key: value for key, value in item.items() if key != 'paired_measurements'} for item in summary],
                ensure_ascii=False,
                indent=2,
            )
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('cancel', 'measure'):
        command = commands.add_parser(name)
        command.add_argument('--scenes', type=Path, required=True)
        command.add_argument('--results', type=Path, required=True)
        command.add_argument('--split', choices=('development', 'held_out'), required=True)
        if name == 'cancel':
            command.add_argument('--filter-taps', type=int, default=64)
        else:
            command.add_argument('--calibration', type=Path, required=True)
            command.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    if arguments.command == 'cancel':
        CandidateComparison.cancel(arguments.scenes, arguments.results, arguments.split, arguments.filter_taps)
    else:
        CandidateComparison.measure(
            arguments.scenes, arguments.results, arguments.calibration, arguments.split, arguments.output
        )

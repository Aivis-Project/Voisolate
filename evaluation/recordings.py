"""実録音の参照検索、長尺処理、保存済み予備実験との比較を記録する。"""

import argparse
import json
import resource
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from scipy import signal

from evaluation.report import EvaluationReport
from voisolate import Canceller
from voisolate.audio import AudioSource


class RecordingEvaluation:
    """
    入力台帳に沿って実録音を処理し、品質と処理資源の記録を分けて残す。
    """

    @staticmethod
    def cancel(manifest_path: Path, output_root: Path, filter_taps: int) -> None:
        """
        実録音を最後まで処理し、対応曲と見送り区間を保存する。

        Args:
            manifest_path (Path): name、input、references、role を持つ録音一覧
            output_root (Path): 候補の出力先
            filter_taps (int): 参照位置の配合を推定する区間長の基準サンプル数
        """

        requests: list[dict[str, str]] = []
        for record in json.loads(manifest_path.read_text()):
            directory = output_root / record['name']
            directory.mkdir(parents=True, exist_ok=True)
            input_path = Path(record['input'])
            output_path = directory / 'cancelled.wav'
            started_at = time.perf_counter()
            last_reported_at = started_at

            def progress(done: int, total: int) -> None:
                """
                長尺処理の進捗を30秒以上の間隔で表示する。

                Args:
                    done (int): 確定したサンプル数
                    total (int): 入力の全サンプル数
                """

                nonlocal last_reported_at
                now = time.perf_counter()
                if now - last_reported_at >= 30 or done == total:
                    print(f'{record["name"]}: {done / total:.1%}, {now - started_at:.1f}s elapsed', flush=True)
                    last_reported_at = now

            with Canceller(record['references'], filter_taps=filter_taps) as canceller:
                result = canceller.cancel_file(input_path, output_path, progress=progress)
            metadata = result.metadata()
            metadata.update(
                {
                    'source': record,
                    'wall_seconds': time.perf_counter() - started_at,
                    # 評価環境の Linux では最大 RSS の単位が KiB。複数録音をまとめた場合はプロセス共通の上限
                    'process_peak_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
                    'window_counts': dict(Counter(region.status for region in result.regions)),
                    'matched_references': dict(
                        Counter(region.reference for region in result.regions if region.reference is not None)
                    ),
                }
            )
            output_path.with_suffix('.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + '\n')
            requests.extend(
                (
                    {'input': str(input_path), 'output': str(directory / 'bb7.wav')},
                    {'input': str(output_path), 'output': str(directory / 'cancelled_bb7.wav')},
                )
            )
        (output_root / 'separation-requests.json').write_text(json.dumps(requests, ensure_ascii=False, indent=2) + '\n')

    @staticmethod
    def compare_prestudy(manifest_path: Path, output_path: Path) -> None:
        """
        保存済みの時間対応と歌声ステムを使い、同じ窓で残留を再測定する。

        Args:
            manifest_path (Path): 予備実験の行、フィルタ、声ステムと比較出力の所在
            output_path (Path): 窓別の残留と出力間の声の変化を保存する JSON
        """

        manifest = json.loads(manifest_path.read_text())
        sample_rate = 44100
        window_length = sample_rate * 10
        positions = np.load(manifest['positions'])
        filters = np.load(manifest['filters'])
        reference_paths = manifest.get('references', [manifest.get('reference_vocals')])
        references = [EvaluationReport.load(Path(path), sample_rate)[:, 0] for path in reference_paths]
        outputs = {
            name: EvaluationReport.load(Path(item['path']), sample_rate, correct_gain=item['correct_gain'])[:, 0]
            for name, item in manifest['outputs'].items()
        }
        rows: list[dict[str, Any]] = []
        for position, coefficients in zip(positions, filters):
            start, reference_start = position[:2]
            reference_index = int(position[2]) if len(position) == 3 else 0
            reference = references[reference_index]
            reference_chunk = reference[reference_start - len(coefficients) + 1 : reference_start + window_length]
            component = signal.fftconvolve(reference_chunk, coefficients, mode='valid')
            energy = float(np.sum(component**2))
            row: dict[str, Any] = {
                'start_seconds': float(start / sample_rate),
                'reference': reference_paths[reference_index],
                'outputs': {},
            }
            speech_parts: dict[str, np.ndarray[Any, Any]] = {}
            for name, output in outputs.items():
                chunk = output[start : start + window_length].astype(np.float64)
                projection = component * float(np.dot(chunk, component) / max(energy, 1e-20))
                speech_parts[name] = chunk - projection
                row['outputs'][name] = {
                    'reference_projection_dbfs': float(10 * np.log10(np.mean(projection**2) + 1e-12)),
                    'output_level_dbfs': float(10 * np.log10(np.mean(chunk**2) + 1e-12)),
                }
            row['pairs'] = {}
            for name, (before, after) in manifest['pairs'].items():
                first, second = speech_parts[before], speech_parts[after]
                row['pairs'][name] = {
                    'projection_reduction_db': row['outputs'][before]['reference_projection_dbfs']
                    - row['outputs'][after]['reference_projection_dbfs'],
                    'speech_output_correlation': float(np.corrcoef(first, second)[0, 1]),
                    'speech_output_level_change_db': float(
                        10 * np.log10(max(np.sum(second**2), 1e-20) / max(np.sum(first**2), 1e-20))
                    ),
                }
            rows.append(row)
        summary = {
            name: {
                metric: dict(
                    zip(
                        ('p10', 'median', 'p90'),
                        np.percentile([row['pairs'][name][metric] for row in rows], [10, 50, 90]).tolist(),
                    )
                )
                for metric in ('projection_reduction_db', 'speech_output_correlation', 'speech_output_level_change_db')
            }
            for name in manifest['pairs']
        }
        report = {
            'manifest': manifest,
            'scope': 'Reference-component projection and comparison between outputs; not clean-speech preservation proof.',
            'summary': summary,
            'windows': rows,
        }
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(summary, ensure_ascii=False, indent=2))

    @staticmethod
    def inspect(manifest_path: Path, results_root: Path, output_path: Path) -> None:
        """
        全サンプルを読み直し、保存形式、未適用区間、窓境界を検証する。

        Args:
            manifest_path (Path): 処理した録音の一覧
            results_root (Path): 録音ごとの出力ディレクトリ
            output_path (Path): 検証結果と参照音量の集計を保存する JSON
        """

        reports: list[dict[str, Any]] = []
        for record in json.loads(manifest_path.read_text()):
            directory = results_root / record['name']
            metadata = json.loads((directory / 'cancelled.json').read_text())
            regions = metadata['regions']
            ranges = sorted(interval for region in regions for interval in region['applied_ranges'])
            coverage_stop = 0
            for region in sorted(regions, key=lambda item: item['start_sample']):
                if region['start_sample'] > coverage_stop:
                    raise ValueError(f'Unexamined input interval: {record["name"]} / {coverage_stop}')
                coverage_stop = max(coverage_stop, region['stop_sample'])
            with AudioSource(record['input']) as source, sf.SoundFile(directory / 'cancelled.wav') as output:
                if (source.sample_rate, source.frames, source.channels) != (
                    output.samplerate,
                    output.frames,
                    output.channels,
                ):
                    raise ValueError(f'Output sample layout changed: {record["name"]}')
                if coverage_stop != source.frames or output.subtype != 'FLOAT':
                    raise ValueError(f'Incomplete search or wrong output format: {record["name"]}')
                peak = 0.0
                unchanged_error = 0.0
                input_energy = 0.0
                removed_energy = 0.0
                range_cursor = 0
                # 30秒ずつ照合し、全編の再検証でも波形をメモリへ積み上げない
                for start in range(0, source.frames, source.sample_rate * 30):
                    stop = min(source.frames, start + source.sample_rate * 30)
                    original = source.read(start, stop)
                    actual = output.read(stop - start, dtype='float32', always_2d=True)
                    if not np.all(np.isfinite(actual)):
                        raise ValueError(f'Output contains nonfinite samples: {record["name"]}')
                    peak = max(peak, float(np.max(np.abs(actual))))
                    removed = original.astype(np.float64) - actual
                    input_energy += float(np.sum(original.astype(np.float64) ** 2))
                    removed_energy += float(np.sum(removed**2))
                    permitted = np.zeros(stop - start, dtype=np.bool_)
                    while range_cursor < len(ranges) and ranges[range_cursor][1] <= start:
                        range_cursor += 1
                    for first, last in ranges[range_cursor:]:
                        if first >= stop:
                            break
                        permitted[max(0, first - start) : min(stop - start, last - start)] = True
                    if np.any(~permitted):
                        unchanged_error = max(unchanged_error, float(np.max(np.abs(removed[~permitted]))))
                if peak != metadata['output_peak'] or unchanged_error != 0:
                    raise ValueError(f'Output differs from its processing metadata: {record["name"]}')
                # 境界での差分を近傍の通常の差分と比べ、試聴すべき接続位置を記録する
                boundaries: list[dict[str, float]] = []
                margin = source.sample_rate // 100
                hop_length = round(source.sample_rate * 2.5)
                boundary_positions = set(range(hop_length, source.frames, hop_length))
                # 端数のある最終窓で重みが変わる位置も、通常の2.5秒間隔と分けて含める
                if source.frames > hop_length:
                    boundary_positions.add(source.frames - hop_length)
                for position in sorted(boundary_positions):
                    first = max(0, position - margin)
                    last = min(source.frames, position + margin)
                    original = source.read(first, last)
                    output.seek(first)
                    actual = output.read(last - first, dtype='float32', always_2d=True)
                    changes = np.max(np.abs(np.diff(original - actual, axis=0)), axis=1)
                    boundary_index = position - first - 1
                    boundary_change = float(changes[boundary_index])
                    changes[max(0, boundary_index - 1) : boundary_index + 2] = 0
                    nearby_change = float(np.max(changes))
                    boundaries.append(
                        {
                            'seconds': position / source.sample_rate,
                            'removed_component_step': boundary_change,
                            'step_relative_to_nearby_maximum': boundary_change / max(nearby_change, 1e-12),
                        }
                    )
                reference_levels = {}
                for reference in sorted({region['reference'] for region in regions if region['reference'] is not None}):
                    levels = [
                        10 * np.log10(max(region['estimated_reference_energy_ratio'], 1e-20))
                        for region in regions
                        if region['reference'] == reference and region['status'] == 'applied'
                    ]
                    reference_levels[reference] = {
                        'window_count': len(levels),
                        'estimated_reference_to_input_median_db': float(np.median(levels)),
                    }
                reports.append(
                    {
                        'name': record['name'],
                        'algorithm_revision': metadata['algorithm_revision'],
                        'sample_rate': source.sample_rate,
                        'frames': source.frames,
                        'channels': source.channels,
                        'duration_seconds': source.frames / source.sample_rate,
                        'subtype': output.subtype,
                        'peak': peak,
                        'maximum_change_outside_applied_ranges': unchanged_error,
                        'measured_removed_energy_ratio': removed_energy / input_energy if input_energy > 0 else None,
                        'classification': 'matched_reference' if reference_levels else 'no_confirmed_reference',
                        'reference_levels': reference_levels,
                        'window_counts': dict(Counter(region['status'] for region in regions)),
                        'skip_reasons': dict(
                            Counter(region['reason'] for region in regions if region['status'] == 'skipped')
                        ),
                        'wall_seconds': metadata['wall_seconds'],
                        'process_peak_rss_bytes': metadata['process_peak_rss_bytes'],
                        'largest_boundary_changes': sorted(
                            boundaries, key=lambda item: item['step_relative_to_nearby_maximum'], reverse=True
                        )[:10],
                    }
                )
            print(f'Inspected all samples: {record["name"]}', flush=True)
        output_path.write_text(json.dumps(reports, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('cancel', 'compare-prestudy', 'inspect'))
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--filter-taps', type=int, default=64)
    parser.add_argument('--results', type=Path)
    arguments = parser.parse_args()
    if arguments.command == 'cancel':
        RecordingEvaluation.cancel(arguments.manifest, arguments.output, arguments.filter_taps)
    elif arguments.command == 'compare-prestudy':
        RecordingEvaluation.compare_prestudy(arguments.manifest, arguments.output)
    else:
        if arguments.results is None:
            parser.error('inspect requires --results')
        RecordingEvaluation.inspect(arguments.manifest, arguments.results, arguments.output)

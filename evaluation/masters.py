"""同一音源と別マスターの参照について、整列とフィルタ長の効果を比較する。"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from voisolate.audio import AudioSource
from voisolate.filtering import ReferenceFilter
from voisolate.matching import ReferenceIndex, WaveformAlignment


class MasterComparison:
    """
    係数推定に使わない小区間で、予測した参照成分の残留を測る。
    """

    @staticmethod
    def run(manifest_path: Path, output_path: Path) -> None:
        """
        同じ入力窓で、整数整列、小数整列、長い FIR を比べる。

        Args:
            manifest_path (Path): input、reference、name、kind、positions_seconds を持つ比較対象一覧
            output_path (Path): 窓別の測定と集計結果の保存先
        """

        records = json.loads(manifest_path.read_text())
        rows: list[dict[str, Any]] = []
        configurations = ((64, False), (64, True), (512, True))
        for record in records:
            with AudioSource(record['input']) as source, AudioSource(record['reference']) as reference:
                index = ReferenceIndex([reference])
                for seconds in record['positions_seconds']:
                    start = round(seconds * source.sample_rate)
                    target = source.read(start, min(source.frames, start + source.sample_rate * 5))
                    candidates = index.search(ReferenceIndex.extract(source, seconds, len(target) / source.sample_rate))
                    alignments = [
                        alignment
                        for candidate in candidates
                        if (alignment := WaveformAlignment.refine(target, source.sample_rate, reference, candidate))
                        is not None
                    ]
                    for taps, has_fractional_alignment in configurations:
                        best_estimate = None
                        best_alignment = None
                        for alignment in alignments:
                            offset = alignment.start_seconds
                            if has_fractional_alignment is False:
                                offset = round(offset * source.sample_rate) / source.sample_rate
                            left_context = taps - 1 - taps // 2
                            aligned = WaveformAlignment.sample(
                                reference,
                                offset - left_context / source.sample_rate * alignment.rate_ratio,
                                len(target) + taps - 1,
                                source.sample_rate,
                                alignment.rate_ratio,
                            )
                            estimate = ReferenceFilter.estimate(target, aligned, source.sample_rate, taps)
                            if estimate is not None and (
                                best_estimate is None or estimate.improvement > best_estimate.improvement
                            ):
                                best_estimate = estimate
                                best_alignment = alignment
                        row: dict[str, Any] = {
                            'name': record['name'],
                            'kind': record['kind'],
                            'input_seconds': seconds,
                            'filter_taps': taps,
                            'has_fractional_alignment': has_fractional_alignment,
                            'is_applied': best_estimate is not None,
                            'held_out_projection_change_db': 0.0,
                        }
                        if best_estimate is not None and best_alignment is not None:
                            # 係数と音量を推定した0.5秒区間は、残留の測定からすべて除く
                            ## これは重なった窓を統合する前のフィルタ単体の検証であり、主声を含む全出力の音量比ではない
                            block_length = max(taps * 4, round(source.sample_rate * 0.5))
                            held_out = (np.arange(len(target)) // block_length) % 2 == 1
                            prediction = best_estimate.audio[held_out].astype(np.float64)
                            original = target[held_out].astype(np.float64)
                            residual = original - prediction
                            before = float(np.sum(original * prediction))
                            after = float(np.sum(residual * prediction))
                            row.update(
                                {
                                    'reference_seconds': best_alignment.start_seconds,
                                    'rate_ratio': best_alignment.rate_ratio,
                                    'estimated_reference_energy_ratio': best_estimate.energy_ratio,
                                    'held_out_projection_change_db': float(
                                        20 * np.log10(max(abs(after), 1e-20) / max(abs(before), 1e-20))
                                    ),
                                }
                            )
                        rows.append(row)
            print(f'Measured {record["name"]}: {len(record["positions_seconds"])} windows.', flush=True)
        summary: list[dict[str, Any]] = []
        for record in records:
            for taps, has_fractional_alignment in configurations:
                selected = [
                    row
                    for row in rows
                    if row['name'] == record['name']
                    and row['filter_taps'] == taps
                    and row['has_fractional_alignment'] == has_fractional_alignment
                ]
                summary.append(
                    {
                        'name': record['name'],
                        'kind': record['kind'],
                        'filter_taps': taps,
                        'has_fractional_alignment': has_fractional_alignment,
                        'window_count': len(selected),
                        'applied_count': sum(row['is_applied'] for row in selected),
                        'held_out_projection_change_median_db': float(
                            np.median([row['held_out_projection_change_db'] for row in selected])
                        ),
                        'fraction_below_minus_20db': float(
                            np.mean([row['held_out_projection_change_db'] <= -20 for row in selected])
                        ),
                    }
                )
        report = {
            'manifest': records,
            'scope': 'Held-out scalar projection onto a reference prediction fitted on other samples. Not complete residual energy or isolated-vocal quality.',
            'summary': summary,
            'windows': rows,
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    MasterComparison.run(arguments.manifest, arguments.output)

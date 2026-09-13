"""測定値から代表発話を選び、同じ音量条件で比較できる試聴音声を保存する。"""

import argparse
import html
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from evaluation.report import EvaluationReport


class ListeningExamples:
    """
    条件ごとの失敗例、中央値付近、無作為抽出を、比較用の音声一覧へまとめる。
    """

    @staticmethod
    def export(report_path: Path, scenes_path: Path, results_root: Path, output_root: Path) -> None:
        """
        最終出力の全誤差で代表例を選び、5条件の試聴用 WAV を作る。

        Args:
            report_path (Path): 発話別の測定結果
            scenes_path (Path): 元音声と発話位置を記録したシーン一覧
            results_root (Path): 減算と後段分離の出力先
            output_root (Path): 試聴用 WAV と一覧の保存先
        """

        report = json.loads(report_path.read_text(encoding='utf-8'))
        scenes = {scene['name']: scene for scene in json.loads(scenes_path.read_text(encoding='utf-8'))}
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in report['measurements']:
            if row['label'] != 'cancelled_bb7':
                continue
            scene = scenes[row['scene']]
            condition = scene['condition'] + ('-effects' if scene.get('has_effect') is True else '')
            grouped[condition].append(row)
        generator = random.Random(20260913)
        labels = {
            'clean': '清浄な正解',
            'input': '無処理',
            'bb7': 'Big Beta 7',
            'cancelled': 'Voisolate',
            'cancelled_bb7': 'Voisolate → Big Beta 7',
        }
        condition_labels = {
            'music': '歌入り BGM',
            'chorus': 'コーラス入り劇伴',
            'musdb': '正解ステム付き楽曲',
            'aligned': '時間伸縮なし',
            'drift_minus_0.1_percent': '時間伸縮 −0.1%',
            'drift_plus_0.1_percent': '時間伸縮 ＋0.1%',
            'cuts_and_loop': '切り替えと繰り返し',
            'strong_compressor': '強いコンプレッサー',
            'additional_speaker': '参照音声に追加した別話者',
            'wrong_reference': '別の楽曲を参照',
            'no_reference': '参照音源なし',
            'voice_without_matching_reference': '参照と無関係な主声のみ',
            'different_voice_same_accompaniment': '同じ伴奏と異なる声',
        }
        selection_labels = {
            'worst': '全誤差が最大',
            'median': '中央値付近',
            'random': '無作為抽出',
            'failed': '品質基準の不合格例',
        }
        output_root.mkdir(parents=True, exist_ok=True)
        records: list[dict[str, Any]] = []
        sections: list[str] = []
        for condition, rows in sorted(grouped.items()):
            condition_name = condition.removesuffix('-effects')
            condition_title = condition_labels.get(condition_name, condition_name)
            if condition_name in ('music', 'chorus', 'musdb'):
                condition_title += '（効果音あり）' if condition.endswith('-effects') else '（効果音なし）'
            ordered = sorted(rows, key=lambda row: row['metrics']['full_error_db'])
            choices = [
                ('worst', ordered[-1]),
                ('median', ordered[len(ordered) // 2]),
                ('random', generator.choice(ordered)),
            ]
            # 全誤差が大きい発話でも帯域別の品質条件には合格するため、不合格がある条件ではその音も含める
            failed_rows = [row for row in ordered if row.get('is_passed', row.get('is_pass')) is False]
            if failed_rows and all(row.get('is_passed', row.get('is_pass')) is True for _, row in choices):
                choices.append(('failed', failed_rows[-1]))
            for selection, row in choices:
                scene = scenes[row['scene']]
                utterance = scene['utterances'][row['utterance']]
                # 発話の前後を200msだけ含め、子音や息と無音へのつながりを試聴できる形にする
                sample_rate = 44100
                start = max(0, round(utterance['start'] * sample_rate / scene['sample_rate']) - sample_rate // 5)
                stop = round(utterance['stop'] * sample_rate / scene['sample_rate']) + sample_rate // 5
                arrays = {}
                for label in labels:
                    directory = results_root / scene['name'] if 'cancelled' in label else Path(scene['directory'])
                    arrays[label] = EvaluationReport.load(
                        directory / f'{label}.wav', sample_rate, correct_gain='bb7' in label
                    )[start:stop]
                lengths = {len(audio) for audio in arrays.values()}
                if len(lengths) != 1:
                    raise ValueError(f'Listening examples have different lengths: {scene["name"]}')
                # 分離器の既知ゲインを戻した後、比較全体で同じゲインを使って再生時の飽和を避ける
                peak = max(float(np.max(np.abs(audio))) for audio in arrays.values())
                gain = min(1.0, 0.95 / max(peak, 1e-12))
                name = f'{condition}-{selection}'
                directory = output_root / name
                directory.mkdir()
                files = {}
                for label, audio in arrays.items():
                    path = directory / f'{label}.wav'
                    sf.write(path, audio * gain, sample_rate, subtype='FLOAT')
                    files[label] = str(path.relative_to(output_root))
                record = {
                    'condition': condition,
                    'selection': selection,
                    'scene': scene['name'],
                    'utterance': row['utterance'],
                    'is_pass': row.get('is_passed', row.get('is_pass')),
                    'metrics': row['metrics'],
                    'playback_gain': gain,
                    'start_seconds': start / sample_rate,
                    'stop_seconds': (start + next(iter(lengths))) / sample_rate,
                    'files': files,
                }
                records.append(record)
                players = ''.join(
                    f'<td><audio controls preload="none" src="{html.escape(files[label])}"></audio></td>'
                    for label in labels
                )
                status = '合格' if record['is_pass'] else '不合格'
                sections.append(
                    f'<tr><th>{html.escape(condition_title)}<br>{selection_labels[selection]} / 発話 {row["utterance"]}<br>{status}'
                    f'<br>全誤差 {row["metrics"]["full_error_db"]:.1f}dB</th>'
                    f'{players}</tr>'
                )
        (output_root / 'manifest.json').write_text(
            json.dumps(
                {'seed': 20260913, 'source_report': str(report_path), 'examples': records}, ensure_ascii=False, indent=2
            )
            + '\n',
            encoding='utf-8',
        )
        heading = ''.join(f'<th>{html.escape(label)}</th>' for label in labels.values())
        page = (
            '<!doctype html><html lang="ja"><meta charset="utf-8"><title>Voisolate 試聴比較</title>'
            '<style>body{font-family:sans-serif;margin:24px;line-height:1.6;background:#16191d;color:#eee}'
            'table{border-collapse:collapse;table-layout:fixed;width:100%}th,td{border:1px solid #555;padding:8px}'
            'audio{width:100%;min-width:140px}th{text-align:left;font-weight:normal}th:first-child{width:200px}</style>'
            '<h1>Voisolate 試聴比較</h1>'
            '<p>最終出力の全誤差が最大の発話、中央値付近の発話、固定乱数で選んだ発話を比較できます。<br>'
            'この3例に品質基準の不合格例が入らない条件では、不合格の発話を1例追加しています。<br>'
            'Big Beta 7 の既知の音量補正を戻し、5条件へ共通の再生ゲインを掛けています。<br>'
            '全誤差は、清浄な主声との差のエネルギーを主声比で示した値で、小さいほど正解に近い出力です。</p>'
            f'<table><thead><tr><th>条件と発話</th>{heading}</tr></thead><tbody>{"".join(sections)}</tbody></table></html>'
        )
        (output_root / 'index.html').write_text(page, encoding='utf-8')
        print(f'Exported {len(records)} listening comparisons: {output_root}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--results', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    ListeningExamples.export(arguments.report, arguments.scenes, arguments.results, arguments.output)

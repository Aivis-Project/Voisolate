"""シーン全体の処理結果を発話ごとに測り、固定した基準で比較する。"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr
from scipy import signal

from evaluation.metrics import Audio, AudioMetrics


class EvaluationReport:
    """
    歌なし基準の較正、既知の劣化の検出、候補の発話別集計を行う。
    """

    @staticmethod
    def load(path: Path, sample_rate: int, *, correct_gain: bool = False) -> Audio:
        """
        評価波形を読み、既知の音量補正後にモノラル化する。

        Args:
            path (Path): 波形の保存先
            sample_rate (int): 比較に使うサンプルレート
            correct_gain (bool): 分離時の一様な正規化ゲインを戻すか

        Returns:
            Audio: サンプル、1チャンネルの順に並ぶ float32 波形
        """

        audio, source_rate = sf.read(path, dtype='float32', always_2d=True)
        if correct_gain:
            metadata = json.loads(path.with_suffix('.json').read_text())
            audio /= metadata['total_gain']
        if source_rate != sample_rate:
            audio = soxr.resample(audio, source_rate, sample_rate, quality='HQ')
        # 分離器にはステレオで渡し、発話を測る段階で最終出力のモノラルへそろえる
        return np.mean(audio, axis=1, keepdims=True).astype(np.float32)

    @staticmethod
    def measure_scenes(
        scenes_path: Path, labels: tuple[str, ...], results_root: Path | None = None, split: str | None = None
    ) -> list[dict[str, Any]]:
        """
        各シーンの出力から、元の発話区間を取り出して測定する。

        Args:
            scenes_path (Path): シーン情報の JSON
            labels (tuple[str, ...]): input, bb7, cancelled, cancelled_bb7 などの評価出力名
            results_root (Path | None): Voisolate の候補出力を保存したルート
            split (str | None): 測定対象の素材分割 (None なら全分割)

        Returns:
            list[dict[str, Any]]: シーンと発話と条件を含む測定結果の配列
        """

        scenes: list[dict[str, Any]] = json.loads(scenes_path.read_text())
        rows: list[dict[str, Any]] = []
        for scene in scenes:
            if split is not None and scene['split'] != split:
                continue
            directory = Path(scene['directory'])
            sample_rate = 44100
            clean = EvaluationReport.load(directory / 'clean.wav', sample_rate)
            reference_name = (
                'reference_component.wav' if scene['has_true_reference_vocals'] else 'estimated_reference_vocals.wav'
            )
            reference = EvaluationReport.load(directory / reference_name, sample_rate)
            scene_labels = list(labels)
            if results_root is not None:
                if scene['has_effect']:
                    scene_labels.append('without_bgm_bb7')
                if scene['condition'] == 'musdb':
                    scene_labels.extend(('without_reference_vocals_bb7', 'without_reference_vocals_cancelled_bb7'))
            for label in scene_labels:
                result_directory = (
                    results_root / scene['name'] if results_root is not None and 'cancelled' in label else directory
                )
                path = result_directory / f'{label}.wav'
                if path.exists() is False:
                    raise FileNotFoundError(f'Missing evaluation output: {path}')
                output = EvaluationReport.load(path, sample_rate, correct_gain='bb7' in label)
                if len(output) < len(clean):
                    raise ValueError(f'Evaluation output lost samples: {path}')
                for index, utterance in enumerate(scene['utterances']):
                    start = round(utterance['start'] * sample_rate / scene['sample_rate'])
                    stop = round(utterance['stop'] * sample_rate / scene['sample_rate'])
                    metrics = AudioMetrics.measure(
                        clean[start:stop], output[start:stop], sample_rate, reference[start:stop]
                    )
                    rows.append(
                        {
                            'scene': scene['name'],
                            'utterance': index,
                            'label': label,
                            'split': scene['split'],
                            'condition': scene['condition'],
                            'has_effect': scene['has_effect'],
                            'voice_to_bgm_db': scene['voice_to_bgm_db'],
                            'codec': scene['codec'],
                            'input_sample_rate': scene['sample_rate'],
                            'has_true_reference_vocals': scene['has_true_reference_vocals'],
                            'metrics': metrics,
                        }
                    )
        return rows

    @staticmethod
    def calibrate(scenes_path: Path, jvnv_root: Path, output_path: Path) -> None:
        """
        候補を使わずに上限を固定し、劣化音声が不合格になるか確かめる。

        Args:
            scenes_path (Path): 歌なし基準のシーン一覧
            jvnv_root (Path): 非言語発声の注釈がある JVNV のルート
            output_path (Path): 上限と検出結果を保存する JSON
        """

        rows = EvaluationReport.measure_scenes(scenes_path, ('input', 'bb7'))
        # 両分割に基準発話があることを確認し、空の集計から NaN の上限や通過率を作らない
        for split in ('development', 'held_out'):
            if not any(row['split'] == split and row['label'] == 'bb7' for row in rows):
                raise ValueError(f'No Big Beta 7 calibration measurements in split: {split}')
        baseline = [row['metrics'] for row in rows if row['split'] == 'development' and row['label'] == 'bb7']
        limits = AudioMetrics.thresholds(baseline)
        scenes = json.loads(scenes_path.read_text())
        controls: list[dict[str, Any]] = []
        sample_rate = 44100
        for scene in [item for item in scenes if item['split'] == 'development']:
            clean_scene = EvaluationReport.load(Path(scene['directory']) / 'clean.wav', sample_rate)
            utterance = scene['utterances'][0]
            start = round(utterance['start'] * sample_rate / scene['sample_rate'])
            stop = round(utterance['stop'] * sample_rate / scene['sample_rate'])
            clean = clean_scene[start:stop]
            variants: dict[str, Audio] = {
                'attenuate_3db': clean * np.float32(10 ** (-3 / 20)),
                'attenuate_6db': clean * np.float32(10 ** (-6 / 20)),
                'mute': np.zeros_like(clean),
            }
            for cutoff in (4000, 8000):
                filtered = signal.sosfiltfilt(signal.butter(8, cutoff, fs=sample_rate, output='sos'), clean, axis=0)
                variants[f'lowpass_{cutoff}'] = filtered.astype(np.float32)
            # 主声だけから4kHz以上のエネルギーが最大の短区間を選び、切除を模擬する
            high = signal.sosfiltfilt(
                signal.butter(4, 4000, btype='highpass', fs=sample_rate, output='sos'), clean, axis=0
            )
            for milliseconds in (40, 80):
                width = round(sample_rate * milliseconds / 1000)
                high_energy = np.convolve(np.mean(high**2, axis=1), np.ones(width) / width, mode='valid')
                removal_start = int(np.argmax(high_energy))
                deleted = clean.copy()
                deleted[removal_start : removal_start + width] = 0
                variants[f'delete_high_frequency_{milliseconds}ms'] = deleted
            # 低域だけの短い欠損も加え、高域の切除に偏らず指標の寄与を確かめる
            low = signal.sosfiltfilt(signal.butter(4, 1000, fs=sample_rate, output='sos'), clean, axis=0)
            width = round(sample_rate * 0.08)
            low_energy = np.convolve(np.mean(low**2, axis=1), np.ones(width) / width, mode='valid')
            removal_start = int(np.argmax(low_energy))
            envelope = np.ones(width, dtype=np.float32)
            fade_length = round(sample_rate * 0.01)
            envelope[:fade_length] = np.linspace(0, 1, fade_length)
            envelope[-fade_length:] = envelope[:fade_length][::-1]
            deleted = clean.copy()
            deleted[removal_start : removal_start + width] -= (
                low[removal_start : removal_start + width] * envelope[:, None]
            ).astype(np.float32)
            variants['remove_low_band_80ms'] = deleted
            for name, audio in variants.items():
                metrics = AudioMetrics.measure(clean, audio, sample_rate, np.zeros_like(clean))
                controls.append(
                    {
                        'scene': scene['name'],
                        'control': name,
                        'is_detected': not AudioMetrics.passes(metrics, limits),
                        'detecting_metrics': [
                            key
                            for key, limit in limits.items()
                            if metrics.get(key) is not None and metrics[key] > limit
                        ],
                        'metrics': metrics,
                    }
                )

        # 非言語発声は注釈にある実区間を削除し、叫びや笑いの欠損に対する感度を測る
        for speaker in ('F1', 'F2', 'M1', 'M2'):
            for emotion in ('happy', 'fear', 'sad'):
                annotation = sorted((jvnv_root / 'nv_label' / speaker).glob(f'{speaker}_{emotion}_*.txt'))[0]
                audio_path = next((jvnv_root / speaker).rglob(f'{annotation.stem}.wav'))
                clean = EvaluationReport.load(audio_path, sample_rate)
                output = clean.copy()
                for line in annotation.read_text().splitlines():
                    start_text, stop_text, _ = line.split()
                    output[round(float(start_text) * sample_rate) : round(float(stop_text) * sample_rate)] = 0
                metrics = AudioMetrics.measure(clean, output, sample_rate, np.zeros_like(clean))
                controls.append(
                    {
                        'scene': str(audio_path),
                        'control': 'delete_nonverbal',
                        'is_detected': not AudioMetrics.passes(metrics, limits),
                        'detecting_metrics': [
                            key
                            for key, limit in limits.items()
                            if metrics.get(key) is not None and metrics[key] > limit
                        ],
                        'metrics': metrics,
                    }
                )
        control_summary = {
            name: {
                'count': sum(row['control'] == name for row in controls),
                'detected': sum(row['control'] == name and row['is_detected'] for row in controls),
            }
            for name in sorted({row['control'] for row in controls})
        }
        pass_rates = {
            split: float(
                np.mean(
                    [
                        AudioMetrics.passes(row['metrics'], limits)
                        for row in rows
                        if row['split'] == split and row['label'] == 'bb7'
                    ]
                )
            )
            for split in ('development', 'held_out')
        }
        report = {
            'revision': AudioMetrics.REVISION,
            'thresholds': limits,
            'baseline_pass_rates': pass_rates,
            'control_summary': control_summary,
            'controls': controls,
            'measurements': rows,
        }
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(
            json.dumps({'thresholds': limits, 'baseline_pass_rates': pass_rates, 'controls': control_summary}, indent=2)
        )


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenes', type=Path, required=True)
    parser.add_argument('--jvnv-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    EvaluationReport.calibrate(arguments.scenes, arguments.jvnv_root, arguments.output)

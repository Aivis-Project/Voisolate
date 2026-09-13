"""ローカルの評価音源を固定乱数で選び、採否と利用条件を記録する。"""

import argparse
import csv
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from evaluation.metrics import AudioMetrics


class DataInventory:
    """
    清浄な主声、参照音楽、効果音の評価用台帳を生成する。
    """

    SEED = 20260913
    EFFECT_LABELS = {
        'Explosion',
        'Shatter',
        'Whoosh_and_swoosh_and_swish',
        'Engine',
        'Walk_and_footsteps',
        'Thump_and_thud',
        'Gunshot_and_gunfire',
        'Crash_cymbal',
        'Mechanisms',
    } - {'Crash_cymbal'}

    @staticmethod
    def measure_speaker(task: tuple[Path, dict[str, str]]) -> dict[str, Any]:
        """
        話者単位で最大10発話の実効帯域を測る。

        Args:
            task (tuple[Path, dict[str, str]]): データセットのディレクトリと話者のメタデータ

        Returns:
            dict[str, Any]: 抽出した発話と、中央値による帯域選別の結果
        """

        root, metadata = task
        speaker_id = metadata['name']
        files = sorted((root / 'data' / speaker_id / 'wav').glob('*.wav'))
        # 話者ごとに乱数系列を固定し、別話者の増減から独立させる
        generator = random.Random(f'{DataInventory.SEED}:{speaker_id}')
        selected = generator.sample(files, min(10, len(files)))
        utterances: list[dict[str, Any]] = []
        for path in selected:
            audio, sample_rate = sf.read(path, dtype='float32', always_2d=True)
            utterances.append(
                {
                    'path': str(path),
                    'sample_rate': sample_rate,
                    'frames': len(audio),
                    'bandwidth_hz': AudioMetrics.bandwidth(audio.astype(np.float32), sample_rate),
                }
            )
        bandwidth = float(np.median([item['bandwidth_hz'] for item in utterances])) if len(utterances) > 0 else 0.0
        mean_f0 = float(metadata['f0_mean'])
        return {
            'speaker_id': speaker_id,
            'mean_f0_hz': mean_f0,
            'median_bandwidth_hz': bandwidth,
            'is_selected': bandwidth >= 18000 and mean_f0 >= 250,
            'utterances': utterances,
        }

    @staticmethod
    def create(
        speech_root: Path, effects_root: Path, references_root: Path, reference_config_path: Path, output: Path
    ) -> None:
        """
        評価用の入力一覧と、データをまたがない分割を保存する。

        Args:
            speech_root (Path): 話者ごとの発話を持つ公開音声データセットのルート
            effects_root (Path): FSD50K のルート
            references_root (Path): Musics、SoundTracks、Instrumentals の親ディレクトリ
            reference_config_path (Path): 確認用に予約する曲名とコーラスの有無を記した、ローカルの参照設定 JSON
            output (Path): 台帳を保存する JSON ファイル
        """

        # 作品固有の曲名は配布物へ含めず、評価環境ごとの設定ファイルから受け取る
        reference_config = json.loads(reference_config_path.read_text())

        # 音声の読み出しと数値演算だけを並行し、採否は全測定後に同じ規則で決める
        with (speech_root / 'info.csv').open() as file:
            metadata = list(csv.DictReader(file))
        with ThreadPoolExecutor(max_workers=8) as executor:
            speakers = list(executor.map(DataInventory.measure_speaker, ((speech_root, row) for row in metadata)))
        selected_ids = [item['speaker_id'] for item in speakers if item['is_selected'] is True]
        # 両方の分割に主声を残せない台帳は、合成や較正へ渡す前に止める
        if len(selected_ids) < 2:
            raise ValueError('At least two selected speakers are required for development and held-out splits.')
        generator = random.Random(DataInventory.SEED)
        generator.shuffle(selected_ids)
        held_out = set(selected_ids[: max(1, len(selected_ids) // 5)])
        for speaker in speakers:
            speaker['split'] = 'held_out' if speaker['speaker_id'] in held_out else 'development'

        # 既存の声ラベル除外に音楽除外を重ね、対象の効果音だけを取り出す
        effects: list[dict[str, Any]] = []
        with (effects_root / 'se_clips.jsonl').open() as file:
            for line in file:
                item = json.loads(line)
                labels = set(item['labels'])
                if len(labels & DataInventory.EFFECT_LABELS) == 0 or len(labels & {'Music', 'Musical_instrument'}) > 0:
                    continue
                item['split'] = 'held_out' if item['split'] == 'eval' else 'development'
                # 説明欄を確認できない音源は、声や音楽の混入を判定できないため選定から外す
                item['is_selected'] = False
                effects.append(item)
        # 自由記述に残る声・音楽の記載も保守的に除外し、除外理由を件数へ残す
        excluded_metadata_count = 0
        for split_name in ('dev', 'eval'):
            details = json.loads(
                (effects_root / 'FSD50K.metadata' / f'{split_name}_clips_info_FSD50K.json').read_text()
            )
            for item in effects:
                detail = details.get(item['clip_id'])
                if detail is None:
                    continue
                item['uploader'] = detail.get('uploader', '')
                text = ' '.join([detail.get('title', ''), ' '.join(detail.get('tags', []))]).lower()
                has_voice_or_music = any(
                    word in text
                    for word in (
                        'speech',
                        'talking',
                        'scream',
                        'singing',
                        'music',
                        'vocal',
                        'song',
                        'shout',
                        'crowd',
                        'laugh',
                    )
                )
                item['is_selected'] = not has_voice_or_music
                excluded_metadata_count += int(has_voice_or_music)

        # 確認済みのコーラスと未確認候補を分け、未確認候補を歌なし基準へ混ぜない
        ## 曲名はリポジトリに含めないローカルの参照設定から読む
        confirmed_chorus = tuple(reference_config['confirmed_chorus'])
        unconfirmed_chorus = tuple(reference_config['unconfirmed_chorus'])
        references: list[dict[str, Any]] = []
        for directory in ('Musics', 'SoundTracks', 'Instrumentals'):
            for path in sorted((references_root / directory).iterdir()):
                if path.is_file() is False:
                    continue
                info = sf.info(path)
                chorus = 'none'
                if directory == 'SoundTracks':
                    if any(name in path.stem for name in confirmed_chorus):
                        chorus = 'confirmed'
                    elif any(name in path.stem for name in unconfirmed_chorus):
                        chorus = 'unconfirmed'
                references.append(
                    {
                        'path': str(path),
                        'kind': directory,
                        'chorus': chorus,
                        'sample_rate': info.samplerate,
                        'channels': info.channels,
                        'frames': info.frames,
                        'duration_seconds': info.duration,
                    }
                )

        # 台帳にはローカルの所在を残し、配布パッケージには音源を含めない
        output.parent.mkdir(parents=True, exist_ok=True)
        report = {
            'revision': AudioMetrics.REVISION,
            'seed': DataInventory.SEED,
            'selection': {'minimum_bandwidth_hz': 18000, 'minimum_mean_f0_hz': 250, 'maximum_utterances': 10},
            'reference_config': reference_config,
            'speakers': speakers,
            'effects': effects,
            'references': references,
            'summary': {
                'speaker_count': len(speakers),
                'selected_speaker_count': len(selected_ids),
                'held_out_speaker_count': len(held_out),
                'effect_count': len(effects),
                'metadata_excluded_effect_count': excluded_metadata_count,
            },
        }
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(report['summary'], ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--speech-root', type=Path, required=True)
    parser.add_argument('--effects-root', type=Path, required=True)
    parser.add_argument('--references-root', type=Path, required=True)
    parser.add_argument('--reference-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    arguments = parser.parse_args()
    DataInventory.create(
        arguments.speech_root,
        arguments.effects_root,
        arguments.references_root,
        arguments.reference_config,
        arguments.output,
    )

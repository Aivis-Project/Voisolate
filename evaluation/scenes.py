"""清浄な発話、音楽、効果音を既知の音量比で重ね、評価用シーンを作る。"""

import argparse
import json
import random
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from evaluation.metrics import Audio, AudioMetrics


class SceneBuilder:
    """
    分割済みの音源から、発話単位で測定できるシーンと対照を生成する。
    """

    SEED = 20260913
    DURATION = 36
    RATIOS = (-6, -6, 0, 0, 6, 12)

    @staticmethod
    def instrumental_reference(song: Path, output_root: Path) -> Path:
        """
        正解の楽器ステムを足し、歌声を含まない参照を保存する。

        Args:
            song (Path): MUSDB18-HQ の1曲のディレクトリ
            output_root (Path): 評価に使う参照の保存先

        Returns:
            Path: float32 の楽器参照ファイル
        """

        output = output_root / song.parent.name / song.name / 'instrumental.wav'
        if output.exists():
            return output
        output.parent.mkdir(parents=True, exist_ok=True)
        # 分離出力からの差分を使わず、配布された3つの正解ステムを直接加算する
        with (
            sf.SoundFile(song / 'bass.wav') as bass,
            sf.SoundFile(song / 'drums.wav') as drums,
            sf.SoundFile(song / 'other.wav') as other,
            TemporaryDirectory(prefix='.instrumental-', dir=output.parent) as temporary,
        ):
            temporary_path = Path(temporary) / 'instrumental.wav'
            with sf.SoundFile(
                temporary_path, mode='w', samplerate=bass.samplerate, channels=bass.channels, subtype='FLOAT'
            ) as destination:
                for start in range(0, bass.frames, bass.samplerate * 10):
                    count = min(bass.samplerate * 10, bass.frames - start)
                    chunk = bass.read(count, dtype='float32', always_2d=True)
                    chunk += drums.read(count, dtype='float32', always_2d=True)
                    chunk += other.read(count, dtype='float32', always_2d=True)
                    destination.write(chunk)
            # 中断したファイルを次回の完成済み参照として再利用しない
            temporary_path.replace(output)
        return output

    @staticmethod
    def read(path: Path, sample_rate: int, start_seconds: float = 0, duration_seconds: float | None = None) -> Audio:
        """
        指定した区間を読み、評価先のサンプルレートとステレオへそろえる。

        Args:
            path (Path): 音声ファイル
            sample_rate (int): 評価先のサンプルレート
            start_seconds (float): 読み出し開始秒
            duration_seconds (float | None): 読み出す長さ (None なら末尾まで)

        Returns:
            Audio: float32 のステレオ波形
        """

        with sf.SoundFile(path) as source:
            source.seek(min(source.frames, round(start_seconds * source.samplerate)))
            frames = -1 if duration_seconds is None else round(duration_seconds * source.samplerate)
            audio = source.read(frames, dtype='float32', always_2d=True)
            source_rate = source.samplerate
        if source_rate != sample_rate:
            audio = soxr.resample(audio, source_rate, sample_rate, quality='HQ').astype(np.float32)
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] != 2:
            raise ValueError(f'Evaluation audio must be mono or stereo: {path}')
        return audio.astype(np.float32)

    @staticmethod
    def voice(speaker: dict[str, Any], sample_rate: int) -> tuple[Audio, list[dict[str, Any]]]:
        """
        1話者の発話を、切り詰めずに間を空けて配置する。

        Args:
            speaker (dict[str, Any]): 台帳の話者情報
            sample_rate (int): 合成シーンのサンプルレート

        Returns:
            tuple[Audio, list[dict[str, Any]]]: 主声の波形と元ファイルに対応する発話区間
        """

        output = np.zeros((SceneBuilder.DURATION * sample_rate, 2), dtype=np.float32)
        cursor = round(0.8 * sample_rate)
        utterances: list[dict[str, Any]] = []
        for item in speaker['utterances']:
            audio = SceneBuilder.read(Path(item['path']), sample_rate)
            # 末尾まで収まる発話を選び、長い発話は丸ごと次の候補へ進む
            if len(audio) < sample_rate // 2 or cursor + len(audio) > len(output) - sample_rate // 2:
                continue
            active = AudioMetrics.active_samples(audio, sample_rate)
            if not np.any(active):
                continue
            gain = 0.05 / np.sqrt(np.mean(audio[active].astype(np.float64) ** 2))
            output[cursor : cursor + len(audio)] = audio * gain
            utterances.append(
                {
                    'path': item['path'],
                    'start': cursor,
                    'stop': cursor + len(audio),
                    'source_gain': float(gain),
                }
            )
            cursor += len(audio) + round(0.7 * sample_rate)
        if len(utterances) < 2:
            raise ValueError(f'Not enough complete utterances fit in the scene: {speaker["speaker_id"]}')
        return output, utterances

    @staticmethod
    def encode(audio: Audio, sample_rate: int, codec: str) -> Audio:
        """
        混合後に配信相当の圧縮を掛け、時刻とサンプル数を保持して戻す。

        Args:
            audio (Audio): 混合済み波形
            sample_rate (int): 波形のサンプルレート
            codec (str): aac, vorbis, none のいずれか

        Returns:
            Audio: 元の長さへそろえた圧縮後の float32 波形
        """

        if codec == 'none':
            return audio.copy()
        with TemporaryDirectory(prefix='voisolate-codec-') as temporary:
            directory = Path(temporary)
            source_path = directory / 'input.wav'
            compressed_path = directory / ('encoded.m4a' if codec == 'aac' else 'encoded.ogg')
            decoded_path = directory / 'decoded.wav'
            sf.write(source_path, audio, sample_rate, subtype='FLOAT')
            encoder = ['-c:a', 'aac', '-b:a', '128k'] if codec == 'aac' else ['-c:a', 'libvorbis', '-b:a', '192k']
            subprocess.run(
                [
                    'ffmpeg',
                    '-v',
                    'error',
                    '-nostdin',
                    '-i',
                    str(source_path),
                    *encoder,
                    str(compressed_path),
                ],
                check=True,
            )
            subprocess.run(
                [
                    'ffmpeg',
                    '-v',
                    'error',
                    '-nostdin',
                    '-i',
                    str(compressed_path),
                    '-c:a',
                    'pcm_f32le',
                    str(decoded_path),
                ],
                check=True,
            )
            decoded, decoded_rate = sf.read(decoded_path, dtype='float32', always_2d=True)
        if decoded_rate != sample_rate or len(decoded) < len(audio):
            raise ValueError('Codec decoding changed the sample rate or lost input samples.')
        # AAC の最後の符号化フレームに付く余白だけを、既知の入力長で除く
        return decoded[: len(audio)].astype(np.float32)

    @staticmethod
    def build(inventory_path: Path, musdb_root: Path, output_root: Path, mode: str) -> None:
        """
        歌なし基準、または歌入り・コーラス入りの対照付きシーンを作る。

        Args:
            inventory_path (Path): 入力台帳の JSON
            musdb_root (Path): train と test を含む MUSDB18-HQ のルート
            output_root (Path): 合成波形とシーン一覧の保存先
            mode (str): anchors または comparisons
        """

        inventory = json.loads(inventory_path.read_text())
        generator = random.Random(SceneBuilder.SEED)
        requests: list[dict[str, str]] = []
        scenes: list[dict[str, Any]] = []
        output_root.mkdir(parents=True, exist_ok=True)
        for split in ('development', 'held_out'):
            speakers = [item for item in inventory['speakers'] if item['is_selected'] and item['split'] == split]
            generator.shuffle(speakers)
            musdb_split = 'train' if split == 'development' else 'test'
            songs = sorted(path for path in (musdb_root / musdb_split).iterdir() if path.is_dir())
            effects = [
                item for item in inventory['effects'] if item.get('is_selected') is True and item['split'] == split
            ]
            generator.shuffle(effects)
            if len(effects) < min(12, len(speakers)):
                raise ValueError(f'Not enough independent effect clips in split: {split}')
            # 確認用の楽曲は、別版を含めて開発側からまとめて除外する
            music = [item for item in inventory['references'] if item['kind'] == 'Musics']
            held_out_titles = tuple(inventory['reference_config']['held_out_reference_titles'])
            music = [
                item
                for item in music
                if any(title in Path(item['path']).stem for title in held_out_titles) == (split == 'held_out')
            ]
            chorus_name = inventory['reference_config'][
                'development_chorus' if split == 'development' else 'held_out_chorus'
            ]
            chorus = [item for item in inventory['references'] if chorus_name in Path(item['path']).stem]
            conditions = ('anchor',) if mode == 'anchors' else ('music', 'chorus', 'musdb')
            for condition in conditions:
                for index, speaker in enumerate(speakers[:12]):
                    sample_rate = 48000 if index % 2 == 0 else 44100
                    codec = 'vorbis' if index % 2 == 0 else 'aac'
                    ratio = SceneBuilder.RATIOS[index % len(SceneBuilder.RATIOS)]
                    voice, utterances = SceneBuilder.voice(speaker, sample_rate)
                    length = len(voice)
                    song = songs[index % len(songs)]
                    offset_seconds = 5.0 if sf.info(song / 'vocals.wav').duration >= 42 else 0.0
                    vocal = SceneBuilder.read(song / 'vocals.wav', sample_rate, offset_seconds, SceneBuilder.DURATION)
                    # 短い曲は同じ順序で繰り返し、切り替え位置をシーン情報へ残す
                    vocal = np.tile(vocal, (int(np.ceil(length / len(vocal))), 1))[:length]
                    background = np.zeros_like(voice)
                    instrumental_background = np.zeros_like(voice)
                    instrumental_reference: Path | None = None
                    if condition in ('anchor', 'musdb'):
                        for stem in ('bass', 'drums', 'other'):
                            part = SceneBuilder.read(
                                song / f'{stem}.wav', sample_rate, offset_seconds, SceneBuilder.DURATION
                            )
                            background += np.tile(part, (int(np.ceil(length / len(part))), 1))[:length]
                        instrumental_background = background.copy()
                        if condition == 'musdb':
                            background += vocal
                        reference_path = song / 'mixture.wav'
                        instrumental_reference = SceneBuilder.instrumental_reference(
                            song, output_root.parent / 'references' / 'musdb'
                        )
                        if condition == 'anchor':
                            reference_path = instrumental_reference
                    else:
                        item = music[index % len(music)] if condition == 'music' else chorus[0]
                        reference_path = Path(item['path'])
                        # 実曲の抜粋位置は、その曲自身の長さから決める
                        offset_seconds = 5.0 if sf.info(reference_path).duration >= 42 else 0.0
                        background = SceneBuilder.read(
                            reference_path, sample_rate, offset_seconds, SceneBuilder.DURATION
                        )
                        background = np.tile(background, (int(np.ceil(length / len(background))), 1))[:length]
                        # 人声の正解ステムがない実曲では、全参照への射影を補助値として扱う
                        vocal = background.copy()

                    # 既知のダッキングとフェードを、音楽と参照側の正解成分へ同じように掛ける
                    time_axis = np.arange(length) / sample_rate
                    envelope = np.interp(time_axis, [0, 1, 10, 12, 20, 22, 35, 36], [0, 1, 1, 0.35, 0.35, 1, 1, 0])
                    for component in (background, vocal, instrumental_background):
                        component *= envelope[:, None]
                        if index % 3 == 0:
                            component[:] = np.mean(component, axis=1, keepdims=True)
                        elif index % 3 == 1:
                            component[:, 1] *= 0.55
                    active = AudioMetrics.active_samples(voice, sample_rate)
                    voice_rms = np.sqrt(np.mean(voice[active].astype(np.float64) ** 2))
                    background_rms = np.sqrt(np.mean(background[active].astype(np.float64) ** 2))
                    background_gain = float(voice_rms / max(background_rms, 1e-12) * 10 ** (-ratio / 20))
                    background *= background_gain
                    vocal *= background_gain
                    instrumental_background *= background_gain

                    # 効果音あり・なしの対で、主声と BGM の波形および配置を共有する
                    effect = SceneBuilder.read(Path(effects[index]['path']), sample_rate)
                    effect = np.tile(effect, (int(np.ceil(length / len(effect))), 1))[:length]
                    effect *= float(voice_rms / max(np.sqrt(np.mean(effect[active].astype(np.float64) ** 2)), 1e-12))
                    common_gain = min(1.0, 0.8 / max(float(np.max(np.abs(voice + background + effect))), 1e-12))
                    for has_effect in (False,) if condition == 'anchor' else (False, True):
                        name = f'{split}-{condition}-{index:02d}' + ('-effects' if has_effect else '')
                        directory = output_root / name
                        if directory.exists():
                            raise FileExistsError(f'Scene directory already exists: {directory}')
                        directory.mkdir()
                        mixture = (voice + background + (effect if has_effect else 0)) * common_gain
                        counterfactual = (voice + (effect if has_effect else 0)) * common_gain
                        arrays = {
                            'input': SceneBuilder.encode(mixture, sample_rate, codec),
                            'clean': voice * common_gain,
                            'reference_component': vocal * common_gain,
                            'background': background * common_gain,
                        }
                        if condition != 'anchor':
                            arrays['without_bgm'] = SceneBuilder.encode(counterfactual, sample_rate, codec)
                        if condition == 'musdb':
                            # 歌声を取り除いた対でも、主声と楽器と効果音の音量を完全に共有する
                            without_reference_vocals = (
                                voice + instrumental_background + (effect if has_effect else 0)
                            ) * common_gain
                            arrays['without_reference_vocals'] = SceneBuilder.encode(
                                without_reference_vocals, sample_rate, codec
                            )
                        for label, audio in arrays.items():
                            if not np.all(np.isfinite(audio)):
                                raise ValueError(f'Nonfinite generated audio: {name}/{label}')
                            sf.write(directory / f'{label}.wav', audio, sample_rate, subtype='FLOAT')
                        record = {
                            'name': name,
                            'split': split,
                            'condition': condition,
                            'sample_rate': sample_rate,
                            'codec': codec,
                            'voice_to_bgm_db': ratio,
                            'has_effect': has_effect,
                            'effect': effects[index] if has_effect else None,
                            'common_gain': common_gain,
                            'background_gain': background_gain,
                            'speaker_id': speaker['speaker_id'],
                            'utterances': utterances,
                            'reference_path': str(reference_path),
                            'instrumental_reference_path': str(instrumental_reference)
                            if instrumental_reference is not None
                            else None,
                            'channel_edit': index % 3,
                            'reference_offset_seconds': offset_seconds,
                            'has_true_reference_vocals': condition in ('anchor', 'musdb'),
                            'input': str(directory / 'input.wav'),
                            'directory': str(directory),
                        }
                        scenes.append(record)
                        requests.append(
                            {'input': str(directory / 'input.wav'), 'output': str(directory / 'bb7.wav')}
                        )
                        if condition == 'musdb':
                            requests.append(
                                {
                                    'input': str(directory / 'without_reference_vocals.wav'),
                                    'output': str(directory / 'without_reference_vocals_bb7.wav'),
                                }
                            )
                        if has_effect:
                            requests.append(
                                {
                                    'input': str(directory / 'without_bgm.wav'),
                                    'output': str(directory / 'without_bgm_bb7.wav'),
                                }
                            )
                        print(f'Generated: {name}, {len(utterances)} utterances', flush=True)
        (output_root / 'scenes.json').write_text(json.dumps(scenes, ensure_ascii=False, indent=2) + '\n')
        (output_root / 'separation-requests.json').write_text(json.dumps(requests, ensure_ascii=False, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--musdb-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--mode', choices=('anchors', 'comparisons'), required=True)
    arguments = parser.parse_args()
    SceneBuilder.build(arguments.inventory, arguments.musdb_root, arguments.output, arguments.mode)

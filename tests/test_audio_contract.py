# pyright: reportPrivateUsage=false
import errno
import logging
import os
import shutil
import threading
from concurrent.futures import CancelledError
from io import StringIO
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from typing import Any, cast
from unittest.mock import patch

import av
import numpy as np
import pytest
import soundfile as sf
import soxr
from rich.console import Console
from scipy import signal
from typer.testing import CliRunner

from voisolate import (
    VERSION,
    Canceller,
    ProgressUpdate,
    ReferenceTracks,
    SeparationMode,
    Separator,
    Stem,
    cancel,
    cancel_file,
    read_voisolate_tags,
    roformer,
)
from voisolate.__main__ import CLIProgress, app
from voisolate.audio import Audio, AudioSource
from voisolate.canceller import _estimate_window
from voisolate.ensemble import combine_min_fft
from voisolate.filtering import ReferenceEstimate, ReferenceFilter
from voisolate.matching import Alignment, ReferenceIndex, WaveformAlignment
from voisolate.mixing import ReferenceMixing
from voisolate.roformer import _count_chunks, _load_separator_class, _resample_file
from voisolate.spectral import SpectralTransform
from voisolate.timeline import AlignmentAnchor, TimelineAlignment
from voisolate.utils import WorkLock as _WorkLock
from voisolate.utils import work_directory_for


@pytest.mark.parametrize('sample_rate', [8000, 44100, 48000, 96000])
@pytest.mark.parametrize('channels', [1, 2, 8])
def test_spectral_transform_preserves_scipy_samples(sample_rate: int, channels: int) -> None:
    """窓の端・奇数の窓長・多チャンネルでも、SciPy と位相・加算順が一致する。

    x86_64 の Linux ではビット一致するが、Apple Silicon では SciPy の FFT が1チャンネルだけ別の経路を通り 1ulp (3e-17) ずれるので、
    その差だけを許容する。
    """

    window_length = round(sample_rate * 2048 / 48000)
    hop_length = round(sample_rate * 512 / 48000)
    expected = signal.ShortTimeFFT.from_window(
        'hann', sample_rate, window_length, window_length - hop_length, scale_to='magnitude'
    )
    actual = SpectralTransform(sample_rate, window_length, hop_length)
    generator = np.random.default_rng(91)
    for frames in (window_length - window_length // 2, sample_rate + 17):
        for dtype in (np.float32, np.float64):
            audio = generator.normal(size=(channels, frames)).astype(dtype)
            spectrum = expected.stft(audio)
            np.testing.assert_allclose(actual.stft(audio), spectrum, rtol=1e-12, atol=1e-15)
            np.testing.assert_allclose(
                actual.istft(spectrum, k1=frames), expected.istft(spectrum, k1=frames), rtol=1e-12, atol=1e-15
            )
            np.testing.assert_array_equal(actual.t(frames), expected.t(frames))


@pytest.mark.parametrize('is_aggressive', [False, True])
def test_band_mixing_keeps_samples_without_reference(is_aggressive: bool) -> None:
    """帯域分割の裾が参照の無音部分へ伸びても、その場所の声を減算しない。"""

    sample_rate = 16000
    generator = np.random.default_rng(41)
    reference = generator.normal(0, 0.1, (sample_rate, 2)).astype(np.float32)
    reference[6000:10000] = 0
    target = reference + generator.normal(0, 0.02, reference.shape).astype(np.float32)
    prediction = ReferenceMixing.fit(target, [reference], sample_rate, is_aggressive=is_aggressive)
    np.testing.assert_array_equal(prediction[6000:10000], 0)
    assert np.all(np.isfinite(prediction))
    assert float(np.mean(prediction[:5000] ** 2)) > 0.001


@pytest.mark.parametrize('frames,channels', [(1, 1), (240001, 2), (480137, 6)])
def test_unmatched_audio_keeps_samples_and_peak(frames: int, channels: int) -> None:
    """端数のある窓と1サンプル入力でも、元波形をそのまま保持する。"""

    generator = np.random.default_rng(17)
    audio = generator.normal(0, 0.2, (frames, channels)).astype(np.float32)
    audio[-1, -1] = 1.23
    original = audio.copy()
    result = cancel(audio, 48000)
    np.testing.assert_array_equal(result.audio, original)
    np.testing.assert_array_equal(audio, original)
    assert result.frames == frames
    assert result.sample_rate == 48000
    assert result.channels == channels
    assert result.output_peak == float(original[-1, -1]) or result.output_peak == float(np.max(np.abs(original)))
    assert result.estimated_reference_energy_ratio == 0
    assert result.regions[0].start_sample == 0
    assert result.regions[-1].stop_sample == frames


def test_file_output_keeps_float_peaks_and_rejects_overwriting_input(tmp_path: Path) -> None:
    """1.0を超えるピークを保存し、入力自身への書き込みを拒否する。"""

    input_path = tmp_path / 'input.wav'
    output_path = tmp_path / 'output.wav'
    audio = np.array([[1.23, -1.5], [0.1, -0.1]], dtype=np.float32)
    sf.write(input_path, audio, 44100, subtype='FLOAT')
    result = cancel_file(input_path, output_path)
    actual, sample_rate = sf.read(output_path, dtype='float32', always_2d=True)
    np.testing.assert_array_equal(actual, audio)
    assert sample_rate == 44100
    assert sf.info(output_path).subtype == 'FLOAT'
    assert result.audio is None
    with pytest.raises(ValueError, match='Output must differ'):
        cancel_file(input_path, input_path, overwrite=True)
    with pytest.raises(FileExistsError):
        cancel_file(input_path, output_path)
    input_alias = tmp_path / 'input-alias.wav'
    input_alias.hardlink_to(input_path)
    with pytest.raises(ValueError, match='Output must differ'):
        cancel_file(input_path, input_alias, overwrite=True)
    assert input_alias.samefile(input_path)
    np.testing.assert_array_equal(sf.read(input_path, dtype='float32')[0], audio)


@pytest.mark.parametrize('channels,is_aggressive', [(2, False), (8, False), (8, True)])
def test_parallel_cancellation_keeps_audio_and_reports_real_counts(
    tmp_path: Path, channels: int, is_aggressive: bool
) -> None:
    """並列化しても波形と適用区間が一致し、呼び出し元へ検索中の実処理数が届く。"""

    rate = 8000
    generator = np.random.default_rng(631)
    reference = generator.normal(0, 0.1, (rate * 9, channels)).astype(np.float32)
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, rate, subtype='FLOAT')
    target = reference[rate : rate * 8, :2] * np.float32(0.4)
    target += generator.normal(0, 0.01, target.shape).astype(np.float32)
    with patch('os.process_cpu_count', return_value=1), Canceller([path], is_aggressive=is_aggressive) as canceller:
        expected = canceller.cancel(target, rate)
    updates: list[ProgressUpdate] = []
    thread_ids: set[int] = set()

    def report(update: ProgressUpdate) -> None:
        updates.append(update)
        thread_ids.add(threading.get_ident())

    with (
        patch('os.process_cpu_count', return_value=8),
        Canceller([path], is_aggressive=is_aggressive, on_progress_detail=report) as canceller,
    ):
        actual = canceller.cancel(target, rate)
    np.testing.assert_array_equal(actual.audio, expected.audio)
    assert actual.regions == expected.regions
    assert thread_ids == {threading.get_ident()}
    assert any(
        update.stage == 'search' and update.step == 'Verify candidates' and update.completed > 0 for update in updates
    )
    for stage in ('references', 'search', 'subtract'):
        counts = [update for update in updates if update.stage == stage and not update.step]
        assert counts[-1].status == 'completed'
        assert counts[-1].completed == counts[-1].total
        assert [update.completed for update in counts] == sorted(update.completed for update in counts)


def test_interrupted_cancellation_notifies_running_workers(tmp_path: Path) -> None:
    """割り込み時に共有通知を設定し、検索と減算の次の処理単位を停止する。"""

    sample_rate = 8000
    audio = np.zeros((sample_rate, 2), dtype=np.float32)
    reference_path = tmp_path / 'reference.wav'
    sf.write(reference_path, audio, sample_rate, subtype='FLOAT')
    received: list[Event] = []

    def interrupt_index(*args: object, cancel_event: Event, **kwargs: object) -> None:
        received.append(cancel_event)
        raise KeyboardInterrupt

    with patch('voisolate.canceller.ReferenceIndex', side_effect=interrupt_index):
        with Canceller([reference_path]) as canceller, pytest.raises(KeyboardInterrupt):
            canceller.cancel(audio, sample_rate)
    assert len(received) == 1
    assert received[0].is_set()
    with AudioSource(audio, sample_rate) as source, pytest.raises(CancelledError):
        ReferenceIndex.extract(source, 0, 1, cancel_event=received[0])
    with pytest.raises(CancelledError):
        _estimate_window(audio, audio, None, sample_rate, False, 64, 1, received[0])


@pytest.mark.parametrize('width', [80, 120])
def test_cli_status_does_not_round_up_or_restart_completed_stages(width: int) -> None:
    """処理途中を完了と表示せず、完了した工程を詳細通知で再開しない。"""

    stream = StringIO()
    terminal = Console(file=stream, width=width, color_system=None, force_terminal=True)
    with patch('voisolate.__main__.console', terminal):
        progress = CLIProgress(SeparationMode.Ensemble, Stem.Both, 1, 1)
        heights = [len(terminal.render_lines(progress.render(), terminal.options))]
        progress.update(ProgressUpdate('decode', detail='44,100 Hz · 2 channels · 180.00s', status='completed'))
        heights.append(len(terminal.render_lines(progress.render(), terminal.options)))
        progress.update(ProgressUpdate('decode', step='Decode input'))
        progress.update(
            ProgressUpdate(
                'search',
                9999,
                10000,
                'windows',
                'Verify candidates',
                detail='A deliberately long detail that must remain on one terminal row',
            )
        )
        heights.append(len(terminal.render_lines(progress.render(), terminal.options)))
        terminal.print(progress.render())
        progress.finish_file('failed')
    rendered = stream.getvalue()
    assert all(label in rendered for label in ('DONE:', 'RUN:', 'WAIT:', 'FAIL:'))
    assert '99.9%' in rendered
    assert '100.0%  9,999' not in rendered
    assert progress.updates['decode'].status == 'completed'
    assert progress.input_detail == '44,100 Hz · 2 channels · 180.00s'
    assert len(set(heights)) == 1
    assert 'Elapsed:' in rendered
    assert max(len(line) for line in rendered.splitlines()) <= width


def test_flac_progress_completes_only_after_tags_are_saved(tmp_path: Path) -> None:
    """タグ書き込みが失敗した保存を完了扱いせず、部分ファイルも公開しない。"""

    updates: list[ProgressUpdate] = []
    source = tmp_path / 'input.wav'
    target = tmp_path / 'input.voisolate-separate.flac'
    sf.write(source, np.ones((44100, 2), dtype=np.float32), 44100, subtype='FLOAT')
    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = shutil.copyfile
        with Separator(mode='separate', on_progress_detail=updates.append) as separator:
            with patch('mutagen.flac.FLAC.save', side_effect=OSError('Tag write failed')), pytest.raises(OSError):
                separator.separate_file(source)
    saved = [update for update in updates if update.stage == 'save' and update.step in ('', 'Write FLAC')]
    assert any(update.completed == 44100 for update in saved)
    assert all(update.status != 'completed' for update in saved)
    assert target.exists() is False


def test_separator_keeps_legacy_callback_and_reports_saved_outputs(tmp_path: Path) -> None:
    """既存の工程通知を維持し、両ステムが配置された後に保存完了を通知する。"""

    source = tmp_path / 'input.wav'
    sf.write(source, np.full((44100, 2), 0.1, dtype=np.float32), 44100, subtype='FLOAT')
    updates: list[ProgressUpdate] = []
    legacy: list[tuple[str, str]] = []
    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = shutil.copyfile
        with Separator(
            mode='separate',
            on_progress=lambda stage, filename: legacy.append((stage, filename)),
            on_progress_detail=updates.append,
        ) as separator:
            result = separator.separate_file(source, stem='both')
    assert [stage for stage, _ in legacy] == ['decode', 'Big Beta 7', 'save']
    saved = [update for update in updates if update.stage == 'save' and update.status == 'completed']
    assert saved[-1].completed == saved[-1].total == 2
    assert result.output_path is not None and result.output_path.exists()
    assert all(Path(update.detail).exists() for update in saved if update.step == 'Write FLAC')


def test_separator_decodes_m4a_again_when_building_instrumental(tmp_path: Path) -> None:
    """元入力が libsndfile 非対応でも、両ステムの保存まで共通のデコーダーで処理する。"""

    source = tmp_path / 'input.m4a'
    audio = np.linspace(-0.25, 0.25, 44100, dtype=np.float32)[:, None]
    with av.open(str(source), mode='w') as container:
        stream = container.add_stream('aac', rate=44100)
        stream.layout = 'mono'
        frame = av.AudioFrame.from_ndarray(audio.T, format='fltp', layout='mono')
        frame.sample_rate = 44100
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)

    decode_progress: list[int] = []
    with AudioSource(source, on_decode=decode_progress.append) as decoded:
        with patch.object(decoded, '_read_av_block', wraps=decoded._read_av_block) as read_block:
            baseline = decoded.read(0, 100)
            np.testing.assert_array_equal(decoded.read(20, 80), baseline[20:80])
            assert read_block.call_count == 1
        assert max(decode_progress) <= round(100 * 1_000_000 / decoded.sample_rate)
        with decoded.reopen() as reopened:
            assert reopened._av_block_cache is None
            baseline = reopened.read(0, reopened.frames)
        for start in (32000, 7000, 21000):
            np.testing.assert_array_equal(decoded.read(start, start + 4096), baseline[start : start + 4096])
    assert decoded._av_block_cache is None

    def copy_decoded_audio(input_path: Path, output_path: Path) -> None:
        with AudioSource(input_path) as decoded:
            sf.write(output_path, decoded.read(0, decoded.frames), decoded.sample_rate, subtype='FLOAT')

    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = copy_decoded_audio
        with Separator(mode='separate') as separator:
            result = separator.separate_file(source, stem='both')

    assert result.output_path is not None
    assert result.output_path == tmp_path / 'input.voisolate-separate.flac'
    assert result.output_path.exists()
    instrumental, _ = sf.read(tmp_path / 'input.voisolate-separate-inst.flac', dtype='float32')
    assert float(np.max(np.abs(instrumental))) == 0.0


def test_reference_tracks_equal_precombined_channels(tmp_path: Path) -> None:
    """別ファイルのステレオと6チャンネルを併用し、結合済み参照と同じ減算結果を得る。"""

    generator = np.random.default_rng(371)
    sample_rate = 8000
    reference = generator.normal(0, 0.05, (sample_rate * 6, 8)).astype(np.float32)
    target = np.asarray(reference[:, :2] * np.float32(0.3) + reference[:, 4:6] * np.float32(0.6), dtype=np.float32)
    target += generator.normal(0, 0.01, target.shape).astype(np.float32)
    stereo_path, surround_path, combined_path = (
        tmp_path / name for name in ('stereo.wav', 'surround.wav', 'combined.wav')
    )
    input_path = tmp_path / 'input.wav'
    sf.write(stereo_path, reference[:, :2], sample_rate, subtype='FLOAT')
    sf.write(surround_path, reference[:, 2:], sample_rate, subtype='FLOAT')
    sf.write(combined_path, reference, sample_rate, subtype='FLOAT')
    sf.write(input_path, target, sample_rate, subtype='FLOAT')
    tracks = ReferenceTracks([stereo_path, surround_path])
    expected = cancel(target, sample_rate, [combined_path])
    actual = cancel(target, sample_rate, [tracks])
    np.testing.assert_array_equal(actual.audio, expected.audio)
    assert any(region.status == 'applied' for region in actual.regions)
    assert all(
        region.reference == (str(stereo_path), str(surround_path))
        for region in actual.regions
        if region.status == 'applied'
    )
    # 併用した後方のトラックも保存先に使えず、元の参照音声を保つ
    with pytest.raises(ValueError, match='Output must differ'):
        cancel_file(input_path, surround_path, [tracks], overwrite=True)
    np.testing.assert_array_equal(sf.read(surround_path, dtype='float32')[0], reference[:, 2:])


@pytest.mark.parametrize(
    'arguments',
    [
        ['input.wav', 'output.wav'],
        ['-i', 'input.wav', '--overwrite'],
        ['-i', 'input.wav', '--report', 'report.json'],
        ['-i', 'input.wav', '--intermediate-dir', 'intermediate'],
    ],
)
def test_cli_rejects_legacy_syntax(arguments: list[str]) -> None:
    """旧 CLI の位置引数とオプションを Typer の入力エラーにする。"""

    result = CliRunner().invoke(app, arguments)
    assert result.exit_code == 2


def test_cli_reference_folder_matches_explicit_files(tmp_path: Path) -> None:
    """フォルダ指定でも同じ参照を使い、入力自身や既存出力を減算しない。"""

    references = tmp_path / 'references'
    references.mkdir()
    generator = np.random.default_rng(812)
    reference = generator.normal(0, 0.1, (8000 * 6, 1)).astype(np.float32)
    target = reference * np.float32(0.3) + generator.normal(0, 0.02, reference.shape).astype(np.float32)
    reference_path = references / 'music.WAV'
    input_path = references / 'input.wav'
    expected_dir = tmp_path / 'expected'
    actual_dir = tmp_path / 'actual'
    sf.write(reference_path, reference, 8000, subtype='FLOAT')
    sf.write(input_path, target, 8000, subtype='FLOAT')
    (references / 'input-alias.wav').hardlink_to(input_path)
    (references / 'music-alias.wav').hardlink_to(reference_path)
    (references / 'notes.txt').write_text('not audio')
    nested = references / 'nested'
    nested.mkdir()
    (nested / 'broken.wav').write_bytes(b'not audio')

    expected = CliRunner().invoke(
        app,
        ['-i', str(input_path), '-m', 'subtract', '-r', str(reference_path), '-o', str(expected_dir)],
    )
    actual = CliRunner().invoke(
        app,
        ['-i', str(input_path), '-m', 'subtract', '-r', str(references), '-o', str(actual_dir)],
    )
    assert expected.exit_code == actual.exit_code == 0, (expected.output, actual.output)
    expected_path = expected_dir / 'input.voisolate-subtract.flac'
    actual_path = actual_dir / 'input.voisolate-subtract.flac'
    np.testing.assert_array_equal(sf.read(actual_path)[0], sf.read(expected_path)[0])
    assert sf.info(actual_path).subtype == 'PCM_24'
    assert read_voisolate_tags(actual_path) == {
        'VOISOLATE_VERSION': VERSION,
        'VOISOLATE_MODE': 'subtract',
        'VOISOLATE_STEM': 'subtracted',
        'VOISOLATE_REFERENCE': 'applied',
    }
    np.testing.assert_array_equal(sf.read(input_path, dtype='float32', always_2d=True)[0], target)


def test_cli_reference_folder_rejects_empty_selection(tmp_path: Path) -> None:
    """入力しかない参照フォルダを英語のエラーで拒否する。"""

    input_path = tmp_path / 'input.wav'
    sf.write(input_path, np.ones(100, dtype=np.float32), 44100, subtype='FLOAT')
    result = CliRunner().invoke(app, ['-i', str(input_path), '-r', str(tmp_path)])
    assert result.exit_code == 1
    assert 'No audio or video files were found directly in the reference folder.' in result.output


def test_file_output_without_hard_link_support(tmp_path: Path) -> None:
    """ハードリンク非対応の保存先でも出力し、既存ファイルを保持する。"""

    input_path = tmp_path / 'input.wav'
    output_path = tmp_path / 'output.wav'
    audio = np.array([[1.23, -1.5], [0.1, -0.1]], dtype=np.float32)
    sf.write(input_path, audio, 44100, subtype='FLOAT')
    with patch('voisolate.audio.os.link', side_effect=OSError(errno.EPERM, 'Links unsupported')):
        cancel_file(input_path, output_path)
        with pytest.raises(FileExistsError):
            cancel_file(input_path, output_path)
    np.testing.assert_array_equal(sf.read(output_path, dtype='float32', always_2d=True)[0], audio)


def test_cli_reports_unreadable_audio_without_a_traceback(tmp_path: Path) -> None:
    """デコーダーの失敗を CLI のエラー表示へまとめる。"""

    input_path = tmp_path / 'broken.wav'
    reference_path = tmp_path / 'reference.wav'
    input_path.write_bytes(b'not audio')
    sf.write(reference_path, np.ones(8000, dtype=np.float32), 8000, subtype='FLOAT')
    result = CliRunner().invoke(app, ['-i', str(input_path), '-m', 'subtract', '-r', str(reference_path)])
    assert result.exit_code == 1
    assert 'Failed to process' in result.output
    assert 'Traceback' not in result.output


def test_cli_saves_tagged_24_bit_flac(tmp_path: Path) -> None:
    """新 CLI の入出力指定で、専用タグ付きの 24-bit FLAC を作る。"""

    input_path = tmp_path / 'input.wav'
    output_dir = tmp_path / 'output'
    sf.write(input_path, np.linspace(-0.5, 0.5, 44100, dtype=np.float32), 44100, subtype='FLOAT')
    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = shutil.copyfile
        result = CliRunner().invoke(app, ['-i', str(input_path), '-m', 'separate', '-o', str(output_dir)])
    output_path = output_dir / 'input.voisolate-separate.flac'
    assert result.exit_code == 0, result.output
    assert sf.info(output_path).subtype == 'PCM_24'
    assert read_voisolate_tags(output_path) == {
        'VOISOLATE_VERSION': VERSION,
        'VOISOLATE_MODE': 'separate',
        'VOISOLATE_STEM': 'vocals',
        'VOISOLATE_REFERENCE': 'none',
    }


def test_cli_intermediate_names_are_processed_outputs(tmp_path: Path) -> None:
    """中間音声を工程順の名前で保存し、次回の通常実行でスキップする。"""

    input_path = tmp_path / 'recording.wav'
    reference_path = tmp_path / 'reference.wav'
    output_dir = tmp_path / 'output'
    audio = np.linspace(-0.25, 0.25, 44100, dtype=np.float32)
    sf.write(input_path, audio, 44100, subtype='FLOAT')
    sf.write(reference_path, audio, 44100, subtype='FLOAT')

    def cancel_file(source: Path, target: Path) -> SimpleNamespace:
        shutil.copyfile(source, target)
        return SimpleNamespace(regions=[SimpleNamespace(status='applied')])

    with (
        patch('voisolate.separator.Canceller') as canceller,
        patch('voisolate.separator.RoformerSeparator') as model,
    ):
        canceller.return_value.cancel_file.side_effect = cancel_file
        model.return_value.separate_file.side_effect = shutil.copyfile
        first = CliRunner().invoke(
            app,
            [
                '-i',
                str(input_path),
                '-r',
                str(reference_path),
                '--keep-intermediate',
                '-o',
                str(output_dir),
            ],
        )
    expected_names = {
        'recording.voisolate-ensemble.1-subtract.flac',
        'recording.voisolate-ensemble.2-separate.flac',
        'recording.voisolate-ensemble.3-denoise.flac',
    }
    assert first.exit_code == 0, first.output
    assert expected_names <= {path.name for path in output_dir.iterdir()}

    intermediate_path = output_dir / 'recording.voisolate-ensemble.2-separate.flac'
    second = CliRunner().invoke(app, ['-i', str(intermediate_path), '-o', str(output_dir)])
    assert second.exit_code == 0, second.output
    assert 'already processed; use --reprocess' in second.output
    assert (output_dir / 'recording.voisolate-ensemble.2-separate.voisolate-ensemble.flac').exists() is False


def test_multichannel_search_retains_quieter_channel_timing() -> None:
    """異なる時刻のチャンネルを混ぜた入力で、弱い側の参照位置も確認できる。"""

    sample_rate = 8000
    generator = np.random.default_rng(510)
    reference = generator.normal(0, 0.1, (sample_rate * 9, 4)).astype(np.float32)
    first_position = round(1.25 * sample_rate)
    second_position = round(1.30 * sample_rate)
    frames = sample_rate * 5
    # 強いチャンネルの相関が常に勝つ混合を作り、同時に含まれるもう一方の時刻も探す
    mixture = (
        reference[first_position : first_position + frames, 0] * 0.4
        + reference[second_position : second_position + frames, 2]
    )
    target = np.column_stack([mixture, mixture]).astype(np.float32)
    with AudioSource(target, sample_rate) as source, AudioSource(reference, sample_rate) as reference_source:
        anchors = TimelineAlignment.collect(source, [reference_source], ReferenceIndex([reference_source]))
    offsets = [
        anchor.alignment.start_seconds - anchor.input_seconds * anchor.alignment.rate_ratio for anchor in anchors
    ]
    assert any(abs(offset - 1.25) < 1 / sample_rate for offset in offsets)
    assert any(abs(offset - 1.30) < 1 / sample_rate for offset in offsets)


def test_fractional_alignment_keeps_high_frequency_phase() -> None:
    """レート変換と小数サンプル整列を、解析式から作った高域の正解で検証する。"""

    source_rate = 48000
    target_rate = 44100
    time_axis = np.arange(source_rate * 3) / source_rate
    frequencies = np.array([1000, 9100, 17200])
    reference = np.sum(np.sin(2 * np.pi * time_axis[:, None] * frequencies), axis=1).astype(np.float32)[:, None]
    offset = 0.7320103
    ratio = 1.001
    with AudioSource(reference, source_rate) as source:
        actual = WaveformAlignment.sample(source, offset, target_rate, target_rate, ratio)
    expected_time = offset + np.arange(target_rate) / target_rate * ratio
    expected = np.sum(np.sin(2 * np.pi * expected_time[:, None] * frequencies), axis=1)
    assert actual.shape == (target_rate, 1)
    assert np.sqrt(np.mean((actual[:, 0] - expected) ** 2)) < 0.004


def test_vorbis_repeated_seeks_match_sequential_decode(tmp_path: Path) -> None:
    """Vorbis の繰り返しシークで、読み出し位置と末尾のサンプルがずれないことを確認する。"""

    generator = np.random.default_rng(71)
    path = tmp_path / 'reference.ogg'
    audio = generator.normal(0, 0.1, (44100 * 8, 2)).astype(np.float32)
    sf.write(path, audio, 44100, format='OGG', subtype='VORBIS')
    expected, _ = sf.read(path, dtype='float32', always_2d=True)
    # 前後へ移動して同じデコーダーを再利用し、毎回開く検証では出ない位置ずれを再現する
    starts = generator.integers(0, len(expected) - 10000, 50)
    with AudioSource(path) as source:
        for start in starts:
            stop = min(len(expected), int(start) + 70000)
            np.testing.assert_array_equal(source.read(int(start), stop), expected[start:stop])


def test_reference_search_keeps_a_match_before_a_silent_tail() -> None:
    """参照末尾の無音に生じる数値誤差より、実際に一致する位置を優先する。"""

    generator = np.random.default_rng(814)
    sample_rate = 8000
    noise = generator.normal(0, 0.1, (sample_rate * 20, 2)).astype(np.float32)
    coefficients = signal.butter(3, [200, 2200], fs=sample_rate, btype='bandpass', output='sos')
    reference = np.asarray(signal.sosfilt(coefficients, noise, axis=0), dtype=np.float32)
    reference *= np.linspace(0.2, 1, len(reference), dtype=np.float32)[:, None]
    reference = np.pad(reference, ((0, sample_rate * 80), (0, 0)))
    target = reference[sample_rate * 3 : sample_rate * 8].copy()
    target += generator.normal(0, 0.01, target.shape).astype(np.float32)
    with AudioSource(reference, sample_rate) as source, AudioSource(target, sample_rate) as query:
        candidates = ReferenceIndex([source]).search(ReferenceIndex.extract(query, 0, 5))
    assert len(candidates) > 0
    assert abs(candidates[0].start_seconds - 3) <= 0.05
    assert all(candidate.similarity <= 1.000001 for candidate in candidates)


def test_short_recording_rechecks_both_sides_of_a_track_change(tmp_path: Path) -> None:
    """5秒未満の入力内で曲が切り替わっても、両側の参照を独立に確認する。"""

    sample_rate = 16000
    generator = np.random.default_rng(715)
    references: list[Path] = []
    waves: list[Audio] = []
    for index in range(2):
        time_axis = np.arange(sample_rate * 12) / sample_rate
        noise = generator.normal(0, 0.08, (sample_rate * 12, 2)).astype(np.float32)
        coefficients = signal.butter(
            3, [200 + index * 1400, 1300 + index * 1900], btype='bandpass', fs=sample_rate, output='sos'
        )
        wave = np.asarray(signal.sosfilt(coefficients, noise, axis=0), dtype=np.float32)
        wave *= (1 + 0.8 * np.sin(2 * np.pi * time_axis * (0.91 + index * 0.21)))[:, None]
        path = tmp_path / f'reference-{index}.wav'
        sf.write(path, wave, sample_rate, subtype='FLOAT')
        references.append(path)
        waves.append(wave)
    # 主声による曖昧さを加えず、曲の切り替えだけを再現する
    width = sample_rate * 43 // 20
    target = np.concatenate(
        (waves[0][sample_rate * 3 : sample_rate * 3 + width], waves[1][sample_rate * 5 : sample_rate * 5 + width])
    )
    with Canceller(references) as canceller:
        result = canceller.cancel(target, sample_rate)
    assert result.audio is not None
    assert result.audio.shape == target.shape
    assert {region.reference for region in result.regions if region.status == 'applied'} == {
        str(path) for path in references
    }
    assert all(
        region.estimated_reference_energy_ratio is not None for region in result.regions if region.status == 'applied'
    )
    error_ratio = np.sum(result.audio.astype(np.float64) ** 2) / np.sum(target.astype(np.float64) ** 2)
    assert 10 * np.log10(error_ratio) < -12


def test_matched_audio_keeps_a_single_sample_tail(tmp_path: Path) -> None:
    """対応の走査が末尾の1サンプルへ達しても、端まで同じレートと長さで処理する。"""

    sample_rate = 16000
    generator = np.random.default_rng(326)
    reference = generator.normal(0, 0.1, (sample_rate * 32, 1)).astype(np.float32)
    target = reference[: sample_rate * 30 + 1] * np.float32(0.3)
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(target, sample_rate)
    assert result.audio is not None
    assert result.audio.shape == target.shape
    assert result.sample_rate == sample_rate
    assert np.all(np.isfinite(result.audio))
    assert result.regions[-1].stop_sample == len(target)


@pytest.mark.parametrize('has_stop', [False, True])
def test_continuous_reference_keeps_foreground_through_fades_and_stops(tmp_path: Path, has_stop: bool) -> None:
    """フェードで同じ参照を引き続け、実際の停止後と開始前の声をそのまま保つ。"""

    sample_rate = 16000
    frames = sample_rate * 16 + 137
    generator = np.random.default_rng(20260915)
    reference = generator.normal(0, 0.15, (sample_rate * 24, 2)).astype(np.float32)
    coefficients = signal.butter(3, [200, 6500], fs=sample_rate, btype='bandpass', output='sos')
    reference = np.asarray(signal.sosfilt(coefficients, reference, axis=0), dtype=np.float32)
    time_axis = np.arange(len(reference)) / sample_rate
    reference *= (1 + 0.6 * np.sin(2 * np.pi * time_axis * 0.73))[:, None]
    foreground = generator.normal(0, 0.025, (frames, 2)).astype(np.float32)
    aligned = reference[sample_rate * 3 : sample_rate * 3 + frames]
    time_axis = np.arange(frames) / sample_rate
    if has_stop is True:
        gain = ((time_axis >= 2.137) & (time_axis < 12.137)) * 0.6
    else:
        gain = np.interp(time_axis, [0, 2, 4, 7, 9, 12, 14, 17], [0, 0, 0.8, 0.2, 0.2, 0.6, 0, 0])
    background = aligned * gain[:, None]
    target = (foreground + background).astype(np.float32)
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(target, sample_rate)
    assert result.audio is not None
    assert result.audio.shape == target.shape
    # 5秒単位の採用判定で穴が開くと、正解の声との差へ参照がそのまま残る
    error = result.audio.astype(np.float64) - foreground
    ratio = np.sum(error**2) / np.sum(background**2)
    assert 10 * np.log10(ratio) < -25
    # 音の切り替えから10ms以上離れた、参照がない場所の声は元の波形を保つ
    absent = (
        (time_axis < 2.127) | (time_axis >= 12.147) if has_stop is True else (time_axis < 1.99) | (time_axis >= 14.01)
    )
    np.testing.assert_array_equal(result.audio[absent], target[absent])


def test_scene_time_adjustment_keeps_the_same_reference(tmp_path: Path) -> None:
    """同じシーンの途中に短い遅延変更があっても、両側の波形対応を保って減算する。"""

    sample_rate = 16000
    frames = sample_rate * 16
    generator = np.random.default_rng(8279)
    reference = generator.normal(0, 0.12, (sample_rate * 24, 2)).astype(np.float32)
    reference *= (1 + 0.5 * np.sin(np.arange(len(reference)) / sample_rate * 3.7))[:, None]
    boundary = round(sample_rate * 7.113)
    first = sample_rate * 3
    second = first + round(sample_rate * 0.073)
    background = np.concatenate((reference[first : first + boundary], reference[second + boundary : second + frames]))
    foreground = generator.normal(0, 0.01, background.shape).astype(np.float32)
    target = foreground + background
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(target, sample_rate)
    assert result.audio is not None
    # 接続の10msを除く両側で、参照だけが減り、別に重ねた音声は残る
    for start, stop in (
        (sample_rate, boundary - sample_rate // 100),
        (boundary + sample_rate // 100, frames - sample_rate),
    ):
        error = result.audio[start:stop].astype(np.float64) - foreground[start:stop]
        ratio = np.sum(error**2) / np.sum(background[start:stop].astype(np.float64) ** 2)
        assert 10 * np.log10(ratio) < -25


def test_simultaneous_source_positions_preserve_foreground(tmp_path: Path) -> None:
    """異なる遅延の参照が同時に混ざる場合は、片方を選び直すだけでなく両方を減算する。"""

    sample_rate = 16000
    frames = sample_rate * 16
    generator = np.random.default_rng(28063)
    reference = generator.normal(0, 0.12, (sample_rate * 24, 2)).astype(np.float32)
    first = sample_rate * 3
    second = first + round(sample_rate * 0.081)
    primary = reference[first : first + frames]
    delayed = reference[second : second + frames]
    gain = np.where(np.arange(frames) < frames // 2, 0.8, 0.3)[:, None]
    background = (primary * gain + delayed * (1.1 - gain)).astype(np.float32)
    foreground = generator.normal(0, 0.01, background.shape).astype(np.float32)
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(background + foreground, sample_rate)
    assert result.audio is not None
    # 両位置の波形が同時に必要な前半と後半を測り、音量が入れ替わる中央の推定窓は分ける
    for start, stop in ((sample_rate, sample_rate * 5), (sample_rate * 11, sample_rate * 15)):
        error = result.audio[start:stop].astype(np.float64) - foreground[start:stop]
        ratio = np.sum(error**2) / np.sum(background[start:stop].astype(np.float64) ** 2)
        assert 10 * np.log10(ratio) < -30
        foreground_gain = np.sum(result.audio[start:stop] * foreground[start:stop]) / np.sum(
            foreground[start:stop] ** 2
        )
        assert abs(20 * np.log10(foreground_gain)) < 0.2
    assert any(len(region.alternatives) > 0 for region in result.regions)


def test_single_and_simultaneous_positions_within_one_scene(tmp_path: Path) -> None:
    """単独位置だけが鳴る範囲と複数位置が重なる範囲が同じシーンにあっても、両方を減算する。"""

    sample_rate = 16000
    frames = sample_rate * 20
    generator = np.random.default_rng(649215)
    reference = generator.normal(0, 0.15, (sample_rate * 25, 2)).astype(np.float32)
    first = sample_rate * 2
    second = first + round(sample_rate * 0.081)
    gain = np.repeat([1.0, 0.0, 0.8, 0.3], sample_rate * 5)[:, None]
    other = np.repeat([0.0, 1.0, 0.3, 0.8], sample_rate * 5)[:, None]
    background = (reference[first : first + frames] * gain + reference[second : second + frames] * other).astype(
        np.float32
    )
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(background, sample_rate)
    assert result.audio is not None
    # 正解が無音になる対照で、単独位置の除去精度と、重なる両位置の残留を同じ基準で測る
    for start, stop in ((1, 4), (6, 9), (11, 14), (16, 19)):
        selected = slice(sample_rate * start, sample_rate * stop)
        ratio = np.sum(result.audio[selected].astype(np.float64) ** 2) / np.sum(
            background[selected].astype(np.float64) ** 2
        )
        assert 10 * np.log10(ratio) < -60


@pytest.mark.parametrize('reference_channels,target_channels', [(1, 2), (2, 1), (2, 6), (6, 2)])
def test_overlapping_reference_channels_preserve_foreground(
    tmp_path: Path, reference_channels: int, target_channels: int
) -> None:
    """チャンネル数が異なる参照を複数位置で併用しても、残す音を音色補正へ取り込まずに保つ。"""

    sample_rate = 16000
    frames = sample_rate * 16
    generator = np.random.default_rng(483727)
    reference = generator.normal(0, 0.12, (sample_rate * 24, reference_channels)).astype(np.float32)
    mapping = generator.uniform(0.1, 1, (reference_channels, target_channels)) / reference_channels
    first = sample_rate * 3
    second = first + round(sample_rate * 0.081)
    gain = np.where(np.arange(frames) < frames // 2, 0.8, 0.3)[:, None]
    background = (
        (reference[first : first + frames] * gain + reference[second : second + frames] * (1.1 - gain)) @ mapping
    ).astype(np.float32)
    foreground = generator.normal(0, 0.003, background.shape).astype(np.float32)
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(background + foreground, sample_rate)
    assert result.audio is not None
    # チャンネル数を変換する条件で、減算量と独立した主声の振幅を別々に測る
    for start, stop in ((sample_rate, sample_rate * 5), (sample_rate * 11, sample_rate * 15)):
        error = result.audio[start:stop].astype(np.float64) - foreground[start:stop]
        ratio = np.sum(error**2) / np.sum(background[start:stop].astype(np.float64) ** 2)
        foreground_gain = np.sum(result.audio[start:stop] * foreground[start:stop]) / np.sum(
            foreground[start:stop] ** 2
        )
        assert 10 * np.log10(ratio) < -30
        assert abs(20 * np.log10(foreground_gain)) < 0.2
    assert any(len(region.alternatives) > 0 for region in result.regions)


@pytest.mark.parametrize('is_local_overlap', [False, True])
def test_loud_foreground_keeps_both_source_positions(tmp_path: Path, is_local_overlap: bool) -> None:
    """強い主声が重なっても、同じ場面で確認した両方の参照位置を保って減算する。"""

    sample_rate = 16000
    frames = sample_rate * 20
    generator = np.random.default_rng(46210)
    coefficients = signal.butter(3, [150, 1800], fs=sample_rate, btype='bandpass', output='sos')
    reference = np.asarray(
        signal.sosfilt(coefficients, generator.normal(0, 0.12, (sample_rate * 25, 2)), axis=0), dtype=np.float32
    )
    first = sample_rate * 2
    second = first + round(sample_rate * 0.089)
    # 重なりが続く条件に加え、主声が両位置の重なる唯一の区間を覆う条件を作る
    if is_local_overlap is True:
        gain = np.repeat([1.0, 0.8, 0.0, 0.0], sample_rate * 5)[:, None]
        other = np.repeat([0.0, 0.3, 1.0, 1.0], sample_rate * 5)[:, None]
    else:
        gain = np.where(np.arange(frames) < frames // 2, 0.8, 0.3)[:, None]
        other = 1.1 - gain
    background = (reference[first : first + frames] * gain + reference[second : second + frames] * other).astype(
        np.float32
    )
    foreground = np.zeros_like(background)
    # 大きな別音で参照の相対的な一致度だけを下げ、位置の混在そのものは保つ
    foreground_start = 5 if is_local_overlap is True else 3
    foreground[sample_rate * foreground_start : sample_rate * (foreground_start + 5)] = np.asarray(
        signal.sosfilt(
            signal.butter(4, [3500, 6500], fs=sample_rate, btype='bandpass', output='sos'),
            generator.normal(0, 0.5, (sample_rate * 5, 2)),
            axis=0,
        ),
        dtype=np.float32,
    )
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(background + foreground, sample_rate)
    assert result.audio is not None
    selection = slice(sample_rate * (foreground_start + 1), sample_rate * (foreground_start + 4))
    error = result.audio[selection].astype(np.float64) - foreground[selection]
    # 参照の帯域で残留を測り、大きな別音の帯域に生じた推定誤差とは分けて検出する
    error_band = np.asarray(signal.sosfilt(coefficients, error, axis=0), dtype=np.float64)
    background_band = np.asarray(
        signal.sosfilt(coefficients, background[selection].astype(np.float64), axis=0), dtype=np.float64
    )
    ratio = np.sum(error_band**2) / np.sum(background_band**2)
    assert 10 * np.log10(ratio) < -20
    foreground_gain = np.sum(result.audio[selection] * foreground[selection]) / np.sum(foreground[selection] ** 2)
    assert abs(20 * np.log10(foreground_gain)) < 0.2
    assert all(len(region.alternatives) > 0 for region in result.regions if region.status == 'applied')


def test_scene_time_stretch_uses_positions_across_the_scene(tmp_path: Path) -> None:
    """短区間で測った速度に微小な誤差があっても、前後の参照位置からシーン全体を合わせる。"""

    sample_rate = 16000
    frames = sample_rate * 30
    generator = np.random.default_rng(10983)
    coefficients = signal.butter(3, [150, 5000], fs=sample_rate, btype='bandpass', output='sos')
    reference = np.asarray(
        signal.sosfilt(coefficients, generator.normal(0, 0.1, (sample_rate * 45, 2)), axis=0), dtype=np.float32
    )
    background = soxr.resample(reference[sample_rate * 5 :], sample_rate * 0.999, sample_rate, quality='HQ')[:frames]
    foreground = np.asarray(
        signal.sosfilt(coefficients, generator.normal(0, 0.01, (frames, 2)), axis=0), dtype=np.float32
    )
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    # 区間ごとの参照位置は合っていても、速度に小さな誤差が残る観測を再現する
    ## 1つの観測の速度だけをシーン全体へ延ばすと、正しい位置が分かっている後続区間までずれてしまう
    anchors = [AlignmentAnchor(time, 0, Alignment(5 + time * 0.999, 0.999004, 0.9)) for time in np.arange(0, 27.5, 2.5)]
    with patch.object(TimelineAlignment, 'collect', return_value=anchors), Canceller([path]) as canceller:
        result = canceller.cancel(background + foreground, sample_rate)
    assert result.audio is not None
    # 前半と後半の両方で、参照の残留が小さく、重ねた音声は保たれることを確認する
    for start, stop in ((sample_rate, sample_rate * 10), (sample_rate * 20, sample_rate * 29)):
        error = result.audio[start:stop].astype(np.float64) - foreground[start:stop]
        ratio = np.sum(error**2) / np.sum(background[start:stop].astype(np.float64) ** 2)
        assert 10 * np.log10(ratio) < -38


def test_scene_change_keeps_quiet_reference_before_loud_reference() -> None:
    """大きな後半の参照を採る場合も、切り替え前の弱い参照と重なった主声を保つ。"""

    sample_rate = 16000
    frames = sample_rate * 5
    transition = round(sample_rate * 3.5)
    generator = np.random.default_rng(4521)
    first = generator.normal(0, 0.02, (frames, 2)).astype(np.float32)
    second = generator.normal(0, 0.2, (frames, 2)).astype(np.float32)
    foreground = generator.normal(0, 0.1, (frames, 2)).astype(np.float32)
    background = np.concatenate([first[:transition], second[transition:]])
    target = foreground + background
    # 先の参照の一部が早く採用されても、短い検証区間で元の参照を選べる条件にする
    first_ranges = [(0, round(sample_rate * 4.5))]
    second_ranges = [(sample_rate, round(sample_rate * 2.5)), (transition, frames)]
    estimates = [
        ReferenceEstimate(
            first * ReferenceFilter.envelope(frames, sample_rate, first_ranges)[:, None], 0.01, 0.01, first_ranges
        ),
        ReferenceEstimate(
            second * ReferenceFilter.envelope(frames, sample_rate, second_ranges)[:, None], 0.16, 0.12, second_ranges
        ),
    ]
    prediction, ranges = ReferenceFilter.select_segments(target, estimates, sample_rate, 64)
    # 接続の両側で、弱い前半も大きな後半も取り除き、独立した主声だけを残す
    margin = round(sample_rate * 0.02)
    residual = target - prediction
    for start, stop in ((0, transition - margin), (transition + margin, frames)):
        assert np.allclose(residual[start:stop], foreground[start:stop], atol=1e-7)
    assert len(ranges[0]) > 0 and len(ranges[1]) > 0


def test_adjacent_scenes_keep_cancelling_at_the_cut(tmp_path: Path) -> None:
    """別の抜粋へ直結する境界でも、参照の減算量を保つ。"""

    sample_rate = 16000
    generator = np.random.default_rng(822)
    coefficients = signal.butter(3, [150, 5000], btype='bandpass', fs=sample_rate, output='sos')
    reference = np.asarray(
        signal.sosfilt(coefficients, generator.normal(0, 0.1, (sample_rate * 32, 2)), axis=0), dtype=np.float32
    )
    foreground = np.asarray(
        signal.sosfilt(coefficients, generator.normal(0, 0.025, (sample_rate * 16, 2)), axis=0), dtype=np.float32
    )
    background = np.concatenate(
        (reference[sample_rate * 2 : sample_rate * 10], reference[sample_rate * 20 : sample_rate * 28])
    )
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    with Canceller([path]) as canceller:
        result = canceller.cancel(background + foreground, sample_rate)
    assert result.audio is not None
    # 切り替えの両側10msを測り、各シーンの端で減算が弱くなる不具合を捕捉する
    start, stop = round(sample_rate * 7.99), round(sample_rate * 8.01)
    error = result.audio[start:stop].astype(np.float64) - foreground[start:stop]
    ratio = np.sum(error**2) / np.sum(background[start:stop].astype(np.float64) ** 2)
    assert 10 * np.log10(ratio) < -25


def test_loud_interference_does_not_break_a_continuous_reference(tmp_path: Path) -> None:
    """参照が流れ続けている途中で大きな別音が重なっても、その窓を見送らず減算を続ける。"""

    sample_rate = 16000
    generator = np.random.default_rng(2026)
    noise = generator.normal(0, 0.1, (sample_rate * 30, 2)).astype(np.float32)
    coefficients = signal.butter(3, [150, 1800], btype='bandpass', fs=sample_rate, output='sos')
    reference = np.asarray(signal.sosfilt(coefficients, noise, axis=0), dtype=np.float32)
    path = tmp_path / 'reference.wav'
    sf.write(path, reference, sample_rate, subtype='FLOAT')
    # 参照の 2〜22 秒を小さめに混ぜ、9〜13 秒だけ参照より約 20dB 大きい別帯域の音を重ねる
    target = reference[sample_rate * 2 : sample_rate * 22] * np.float32(0.3)
    burst = generator.normal(0, 0.3, (sample_rate * 4, 2)).astype(np.float32)
    burst = np.asarray(
        signal.sosfilt(signal.butter(3, [2500, 6000], btype='bandpass', fs=sample_rate, output='sos'), burst, axis=0),
        dtype=np.float32,
    )
    target[sample_rate * 9 : sample_rate * 13] += burst
    with Canceller([path]) as canceller:
        result = canceller.cancel(target, sample_rate)
    assert result.audio is not None
    inner = [
        region
        for region in result.regions
        if region.start_sample < sample_rate * 13 and region.stop_sample > sample_rate * 9
    ]
    assert len(inner) > 0
    assert all(region.status == 'applied' for region in inner)
    # 別音が重なる窓でも、窓全体へ減算が続いている
    for region in inner:
        covered = sum(last - first for first, last in region.applied_ranges)
        assert covered == region.stop_sample - region.start_sample
    residual = result.audio[sample_rate * 3 : sample_rate * 8] - target[sample_rate * 3 : sample_rate * 8]
    error_ratio = np.sum(result.audio[sample_rate * 3 : sample_rate * 8].astype(np.float64) ** 2) / np.sum(
        target[sample_rate * 3 : sample_rate * 8].astype(np.float64) ** 2
    )
    assert 10 * np.log10(error_ratio) < -12
    assert np.max(np.abs(residual)) > 0
    # 別音が重なった中央でも、正解との差を参照のエネルギーから15dB以上減らせることを確認する
    error = result.audio[sample_rate * 9 : sample_rate * 13].astype(np.float64) - burst
    background = reference[sample_rate * 11 : sample_rate * 15] * np.float32(0.3)
    assert 10 * np.log10(np.sum(error**2) / np.sum(background.astype(np.float64) ** 2)) < -15


def test_refinement_tracks_gain_above_window_average() -> None:
    """元音源の大きな音を強く下げて混ぜた場合も、静かな部分の減算量を保つ。"""

    sample_rate = 48000
    frames = sample_rate * 5
    times = np.arange(frames) / sample_rate
    generator = np.random.default_rng(325084)
    coefficients = signal.butter(3, [150, 6000], btype='bandpass', fs=sample_rate, output='sos')
    reference = np.asarray(signal.sosfilt(coefficients, generator.normal(0, 1, (frames, 2)), axis=0), dtype=np.float32)
    # 参照の後半は10倍大きいが、入力ではその音量を強く下げ、独立した声を同じ大きさで重ねる
    ## 窓全体の平均から音量を求めると、前半の減算に必要な倍率が3倍を超える条件になる
    reference *= np.interp(times, [0, 1.9, 2.1, 5], [0.04, 0.04, 0.4, 0.4])[:, None]
    gains = np.interp(times, [0, 1.9, 2.1, 5], [0.8, 0.8, 0.02, 0.02])
    foreground = np.asarray(
        signal.sosfilt(coefficients, generator.normal(0, 0.002, (frames, 2)), axis=0), dtype=np.float32
    )
    background = reference * gains[:, None]
    target = (foreground + background).astype(np.float32)
    output = target - ReferenceFilter.refine(target, reference, sample_rate)
    # 前半の残留が小さく、全体でも重ねた声の音量が保たれることを確認する
    first, stop = sample_rate // 2, sample_rate * 3 // 2
    error = output[first:stop].astype(np.float64) - foreground[first:stop]
    assert 10 * np.log10(np.sum(error**2) / np.sum(background[first:stop] ** 2)) < -35
    foreground_energy = np.sum(foreground.astype(np.float64) ** 2)
    voice_gain = np.sum(output.astype(np.float64) * foreground) / foreground_energy
    assert 0.98 < voice_gain < 1.01


@pytest.mark.parametrize('has_pause', [False, True])
def test_reference_fade_keeps_cancelling_across_a_pause(has_pause: bool) -> None:
    """参照が途中で休符を挟む場合も、音量が0へ下がるフェードを端まで追従する。"""

    sample_rate = 48000
    frames = sample_rate * 5
    generator = np.random.default_rng(9941)
    coefficients = signal.butter(3, [200, 4000], fs=sample_rate, btype='bandpass', output='sos')
    reference = np.asarray(
        signal.sosfilt(coefficients, generator.normal(0, 0.1, (frames + 63, 2)), axis=0), dtype=np.float32
    )
    if has_pause is True:
        reference[sample_rate * 2 : round(sample_rate * 2.4)] = 0
    # 既知の位置と音量で入力を作り、検索の成否とフェード追従の誤差を分けて確認する
    gain = np.linspace(0.2, 0, frames, dtype=np.float32)
    target = reference[31 : 31 + frames] * gain[:, None]
    estimate = ReferenceFilter.estimate(target, reference, sample_rate, continuous=True)
    assert estimate is not None
    residual_energy = np.sum((target - estimate.audio).astype(np.float64) ** 2)
    input_energy = np.sum(target.astype(np.float64) ** 2)
    assert 10 * np.log10(residual_energy / input_energy) < -35


@pytest.mark.parametrize('frames', [100, 2048, 3000, 44100 * 3 + 123])
def test_streamed_min_fft_matches_audio_separator(tmp_path: Path, frames: int) -> None:
    """区間ごとの合成が、audio-separator の min_fft と同じ長さ・同じ波形を返す。"""

    # audio-separator は読み込み時に onnxruntime を必須で import するため、onnxruntime を依存に含めない Voisolate の経路で読み込んでから import する
    _load_separator_class()
    from audio_separator.separator.ensembler import Ensembler

    rng = np.random.default_rng(0)
    first = np.asarray(rng.standard_normal((frames, 2)) * 0.3, dtype=np.float32)
    second = np.asarray(rng.standard_normal((frames, 2)) * 0.3, dtype=np.float32)
    sf.write(tmp_path / 'first.wav', first, 44100, subtype='FLOAT')
    sf.write(tmp_path / 'second.wav', second, 44100, subtype='FLOAT')
    expected = Ensembler(logging.getLogger('test'), 'min_fft').ensemble([first.T, second.T])
    assert expected is not None
    expected = expected.T
    updates: list[ProgressUpdate] = []
    rate = combine_min_fft(
        tmp_path / 'first.wav', tmp_path / 'second.wav', tmp_path / 'vocals.wav', on_progress_detail=updates.append
    )
    combined, _ = sf.read(tmp_path / 'vocals.wav', dtype='float32')
    assert rate == 44100
    assert combined.shape == expected.shape
    # 最後の半窓は Ensembler が1枚の窓の裾だけで再構成して跳ねる区間なので、その手前までを比較する
    settled = frames // 1024 * 1024
    np.testing.assert_allclose(combined[:settled], expected[:settled], atol=1e-5)
    assert float(np.abs(combined[settled:]).max(initial=0.0)) <= 1.2 * float(np.abs(np.stack([first, second])).max())
    assert updates[-1].status == 'completed' and updates[-1].completed == updates[-1].total


def test_separator_resumes_from_completed_stages(tmp_path: Path) -> None:
    """途中で失敗した実行の完成済み工程を、同じ条件の再実行だけが引き継ぐ。"""

    input_path = tmp_path / 'recording.wav'
    reference_path = tmp_path / 'reference.wav'
    audio = np.linspace(-0.25, 0.25, 44100, dtype=np.float32)
    sf.write(input_path, np.stack([audio, audio], axis=1), 44100, subtype='FLOAT')
    sf.write(reference_path, audio, 44100, subtype='FLOAT')
    calls: list[str] = []

    def cancel_file(source: Path, target: Path) -> SimpleNamespace:
        calls.append('subtract')
        shutil.copyfile(source, target)
        return SimpleNamespace(regions=[SimpleNamespace(status='applied')])

    def make_model(mode: str, *args: object, **kwargs: object) -> SimpleNamespace:
        def separate_file(source: Path, target: Path) -> None:
            calls.append(mode)
            if mode == 'denoise' and 'denoise' not in calls[:-1]:
                raise RuntimeError('simulated crash')
            shutil.copyfile(source, target)

        def ignore(*args: object) -> None:
            return None

        return SimpleNamespace(separate_file=separate_file, restore_device=ignore, release=ignore, move_to=ignore)

    with (
        patch('voisolate.separator.Canceller') as canceller,
        patch('voisolate.separator.RoformerSeparator', side_effect=make_model),
    ):
        canceller.return_value.cancel_file.side_effect = cancel_file
        with Separator(mode='ensemble', references=[reference_path]) as separator:
            with pytest.raises(RuntimeError, match='simulated crash'):
                separator.separate_file(input_path, stem='both')
        work = work_directory_for(input_path, 'ensemble')
        assert (work / 'subtracted.wav').exists() and (work / 'separate.wav').exists()
        assert (work / 'denoise.wav').exists() is False
        updates: list[ProgressUpdate] = []
        with Separator(mode='ensemble', references=[reference_path], on_progress_detail=updates.append) as separator:
            result = separator.separate_file(input_path, stem='both')
    assert calls == ['subtract', 'separate', 'denoise', 'denoise']
    assert result.reference_applied is True
    assert result.output_path is not None and result.output_path.exists()
    assert (tmp_path / 'recording.voisolate-ensemble-inst.flac').exists()
    assert read_voisolate_tags(result.output_path)['VOISOLATE_REFERENCE'] == 'applied'
    assert work.exists() is False
    reused = [update.detail for update in updates if update.detail.startswith('Reused')]
    assert reused == ['Reused subtracted.wav', 'Reused separate.wav']

    # 参照が変わると条件が一致しないため、残っていた工程の音声は使わずに作り直す
    calls.clear()
    with (
        patch('voisolate.separator.Canceller') as canceller,
        patch('voisolate.separator.RoformerSeparator', side_effect=make_model),
    ):
        canceller.return_value.cancel_file.side_effect = cancel_file
        with Separator(mode='ensemble', references=[reference_path]) as separator:
            with pytest.raises(RuntimeError, match='simulated crash'):
                separator.separate_file(input_path, stem='vocals', overwrite=True)
        sf.write(reference_path, audio * 0.5, 44100, subtype='FLOAT')
        calls.clear()
        with Separator(mode='ensemble', references=[reference_path]) as separator:
            with pytest.raises(RuntimeError, match='simulated crash'):
                separator.separate_file(input_path, stem='vocals', overwrite=True)
    assert calls == ['subtract', 'separate', 'denoise']


def test_segmented_inference_joins_segments_without_gaps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """区画ごとの推論結果を余白のクロスフェードでつなぎ、同じ出力なら元の波形が保たれる。"""

    monkeypatch.setattr(roformer, 'SEGMENT_SECONDS', 4)
    rng = np.random.default_rng(0)
    frames = 44100 * 13 + 777
    audio = np.asarray(rng.standard_normal((frames, 2)) * 0.3, dtype=np.float32)
    source = tmp_path / 'input.wav'
    sf.write(source, audio, 44100, subtype='FLOAT')
    calls: list[int] = []

    def separate(path: str, custom_output_names: dict[str, str]) -> list[str]:
        generated = tmp_path / f'{custom_output_names["Vocals"]}.wav'
        shutil.copyfile(path, generated)
        calls.append(sf.info(path).frames)
        return [str(generated)]

    # モデルのロードを伴わずに結合処理だけを試すため、分離器を差し替えた状態を直接組み立てる
    model = roformer.RoformerSeparator.__new__(roformer.RoformerSeparator)
    model.mode = 'separate'
    model.output_dir = tmp_path
    model._temporary_input_dir = None  # pyright: ignore[reportPrivateUsage]
    model._on_progress_detail = None  # pyright: ignore[reportPrivateUsage]
    model._config = roformer.ROFORMER_MODE_CONFIGS['separate']  # pyright: ignore[reportPrivateUsage]
    model._segment_size = None  # pyright: ignore[reportPrivateUsage]
    model.separator = cast(Any, SimpleNamespace(separate=separate, torch_device='cpu'))
    model._model = cast(  # pyright: ignore[reportPrivateUsage]
        Any,
        SimpleNamespace(
            torch_device='cpu',
            overlap=2,
            model_data={'model': {'stft_hop_length': 441}, 'audio': {}, 'inference': {'dim_t': 101}},
            _roformer_chunk_starts=None,
        ),
    )
    merged = model._separate_segments(source, 'input-separate')  # pyright: ignore[reportPrivateUsage]
    result, rate = sf.read(merged, dtype='float32')
    assert rate == 44100
    # 境界 (4.5秒と8.5秒) はチャンク間隔 (0.5秒) の倍数に置かれ、前後にチャンク2つ分 (2秒) の余白が付く
    assert len(calls) == 3
    assert calls[0] == round(44100 * 6.5) and calls[2] == frames - round(44100 * 6.5)
    assert result.shape == audio.shape
    np.testing.assert_allclose(result, audio, atol=1e-6)


def test_instrumental_is_original_minus_vocals(tmp_path: Path) -> None:
    """インストは元音声から声を引いた差分で、リサンプルを挟んでも符号と配置が保たれる。"""

    source = tmp_path / 'input.wav'
    rng = np.random.default_rng(0)
    audio = np.asarray(rng.standard_normal((48000 * 3 + 17, 2)) * 0.25, dtype=np.float32)
    sf.write(source, audio, 48000, subtype='FLOAT')

    def quarter(input_path: Path, output_path: Path) -> None:
        decoded, rate = sf.read(input_path, dtype='float32', always_2d=True)
        sf.write(output_path, soxr.resample(decoded, rate, 44100) * np.float32(0.25), 44100, subtype='FLOAT')

    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = quarter
        with Separator(mode='separate') as separator:
            separator.separate_file(source, stem='both')
    vocals, _ = sf.read(tmp_path / 'input.voisolate-separate.flac', dtype='float32')
    instrumental, _ = sf.read(tmp_path / 'input.voisolate-separate-inst.flac', dtype='float32')

    resampled = soxr.resample(audio, 48000, 44100)
    assert instrumental.shape == vocals.shape == resampled.shape
    np.testing.assert_allclose(instrumental, resampled - vocals, atol=2e-7)


def test_streamed_min_fft_does_not_spike_at_the_tail(tmp_path: Path) -> None:
    """音で終わる入力でも、合成の末尾のピークが入力の範囲を超えて跳ねない。"""

    rate = 44100
    t = np.arange(rate * 3) / rate
    tone = np.asarray(0.8 * np.sin(2 * np.pi * 440 * t), dtype=np.float32)[:, None]
    first = np.repeat(tone, 2, axis=1)
    second = np.repeat(tone * np.float32(0.9), 2, axis=1)
    sf.write(tmp_path / 'first.wav', first, rate, subtype='FLOAT')
    sf.write(tmp_path / 'second.wav', second, rate, subtype='FLOAT')
    combine_min_fft(tmp_path / 'first.wav', tmp_path / 'second.wav', tmp_path / 'vocals.wav')
    combined, _ = sf.read(tmp_path / 'vocals.wav', dtype='float32')
    assert combined.shape == first.shape
    assert float(np.abs(combined).max()) <= 0.8 * 1.05


def test_separate_array_matches_input_format_for_both_stems(tmp_path: Path) -> None:
    """separate() で入力形式へ戻す指定をしたとき、声とインストの配列が同じ形式で返る。"""

    audio = np.asarray(np.linspace(-0.25, 0.25, 16000 * 2), dtype=np.float32)[:, None]

    def half(input_path: Path, output_path: Path) -> None:
        decoded, rate = sf.read(input_path, dtype='float32', always_2d=True)
        stereo = np.repeat(soxr.resample(decoded, rate, 44100), 2, axis=1)
        sf.write(output_path, stereo * np.float32(0.5), 44100, subtype='FLOAT')

    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = half
        with Separator(mode='separate') as separator:
            result = separator.separate(audio, 16000, should_match_input_format=True, stem='both')
    assert result.sample_rate == 16000
    assert result.vocals is not None and result.instrumental is not None
    assert result.vocals.shape == result.instrumental.shape == audio.shape
    np.testing.assert_allclose(result.vocals + result.instrumental, audio, atol=1e-6)


def test_subtract_without_a_match_leaves_no_work_directory(tmp_path: Path) -> None:
    """subtract で参照が一致せずスキップしたとき、再開用の作業フォルダを残さない。"""

    input_path = tmp_path / 'recording.wav'
    reference_path = tmp_path / 'reference.wav'
    sf.write(input_path, np.linspace(-0.25, 0.25, 44100, dtype=np.float32), 44100, subtype='FLOAT')
    sf.write(reference_path, np.zeros(44100, dtype=np.float32), 44100, subtype='FLOAT')

    def cancel_file(source: Path, target: Path) -> SimpleNamespace:
        shutil.copyfile(source, target)
        return SimpleNamespace(regions=[])

    with patch('voisolate.separator.Canceller') as canceller:
        canceller.return_value.cancel_file.side_effect = cancel_file
        with Separator(mode='subtract', references=[reference_path]) as separator:
            with pytest.raises(ValueError, match='No reference matched'):
                separator.separate_file(input_path)
    assert work_directory_for(input_path, 'subtract').exists() is False


@pytest.mark.parametrize('length', [0, 1, 352799, 352800, 352801, 529200, 1_000_000, 2_646_000, 2_646_001])
def test_chunk_count_matches_audio_separator_schedule(length: int) -> None:
    """自前のチャンク数が、audio-separator の配置関数と同じ数になる。"""

    # audio-separator は読み込み時に onnxruntime を必須で import するため、onnxruntime を依存に含めない Voisolate の経路で読み込んでから import する
    _load_separator_class()
    from audio_separator.separator.architectures.mdxc_separator import MDXCSeparator

    schedule = getattr(MDXCSeparator, '_roformer_chunk_starts', None)
    if schedule is None:
        pytest.skip('audio-separator does not expose the chunk schedule')
    for chunk_size, step in ((529200, 264600), (352800, 176400)):
        assert _count_chunks(length, chunk_size, step) == len(schedule(length, chunk_size, step))


def test_library_does_not_write_logs_to_stderr(capsys: pytest.CaptureFixture[str]) -> None:
    """ライブラリは標準エラーへ直接ログを書かず、voisolate と audio_separator のロガーへ流すだけにする。"""

    assert any(isinstance(handler, logging.NullHandler) for handler in logging.getLogger('voisolate').handlers)
    separator_class = _load_separator_class()
    separator_class(log_level=logging.WARNING, output_dir=str(Path.cwd()))
    logger = logging.getLogger('audio_separator.separator')
    assert not any(isinstance(handler, logging.StreamHandler) for handler in logger.handlers)
    logger.warning('Using soundfile for writing.')
    assert capsys.readouterr().err == ''


def test_work_directory_is_locked_while_processing(tmp_path: Path) -> None:
    """同じ入力を別のプロセスが処理中なら、作業フォルダを共有せずにエラーで止まる。"""

    input_path = tmp_path / 'recording.wav'
    sf.write(input_path, np.linspace(-0.25, 0.25, 44100, dtype=np.float32), 44100, subtype='FLOAT')
    work = work_directory_for(input_path, 'separate')
    work.mkdir()
    holder = _WorkLock(work)
    try:
        with patch('voisolate.separator.RoformerSeparator') as model:
            model.return_value.separate_file.side_effect = shutil.copyfile
            with Separator(mode='separate') as separator:
                with pytest.raises(RuntimeError, match='Another process'):
                    separator.separate_file(input_path)
    finally:
        holder.release()
    # ロックが解放されれば同じ作業フォルダで処理でき、完了後にフォルダは消える
    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = shutil.copyfile
        with Separator(mode='separate') as separator:
            result = separator.separate_file(input_path)
    assert result.output_path is not None and result.output_path.exists()
    assert work.exists() is False


def test_inst_only_result_reports_instrumental_peak(tmp_path: Path) -> None:
    """インストだけを保存したとき、結果のピークは保存したインストのものになる。"""

    source = tmp_path / 'input.wav'
    audio = np.asarray(np.linspace(-0.4, 0.4, 44100), dtype=np.float32)[:, None].repeat(2, axis=1)
    sf.write(source, audio, 44100, subtype='FLOAT')

    def quarter(input_path: Path, output_path: Path) -> None:
        decoded, rate = sf.read(input_path, dtype='float32', always_2d=True)
        sf.write(output_path, decoded * np.float32(0.25), rate, subtype='FLOAT')

    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = quarter
        with Separator(mode='separate') as separator:
            result = separator.separate_file(source, stem='inst')
    assert result.output_path == tmp_path / 'input.voisolate-separate-inst.flac'
    assert abs(result.output_peak - 0.3) < 1e-4


@pytest.mark.parametrize('frames', [48000 * 3 + 7, 48000 * 3 + 8])
def test_resample_file_matches_requested_length(tmp_path: Path, frames: int) -> None:
    """48kHz の入力を 44.1kHz へ変換したファイルが、後段と同じ丸めのサンプル数になる。"""

    source = tmp_path / 'in.wav'
    sf.write(source, np.zeros((frames, 2), dtype=np.float32), 48000, subtype='FLOAT')
    expected = round(frames * 44100 / 48000)
    for adjust in (0, 1, -1):
        target = tmp_path / f'out{adjust}.wav'
        _resample_file(source, target, 44100, expected + adjust)
        assert sf.info(target).frames == expected + adjust


def test_resolve_cache_dir_follows_argument_env_xdg_and_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """キャッシュフォルダの解決は引数、環境変数、XDG_CACHE_HOME、既定の順に優先する。"""

    monkeypatch.delenv('VOISOLATE_CACHE_DIR', raising=False)
    monkeypatch.delenv('XDG_CACHE_HOME', raising=False)
    assert roformer.resolve_cache_dir() == Path.home() / '.cache' / 'voisolate'

    xdg_dir = tmp_path / 'xdg'
    monkeypatch.setenv('XDG_CACHE_HOME', str(xdg_dir))
    assert roformer.resolve_cache_dir() == xdg_dir / 'voisolate'

    env_dir = tmp_path / 'env-cache'
    monkeypatch.setenv('VOISOLATE_CACHE_DIR', str(env_dir))
    assert roformer.resolve_cache_dir() == env_dir

    explicit_dir = tmp_path / 'explicit-cache'
    assert roformer.resolve_cache_dir(explicit_dir) == explicit_dir


def test_prepare_local_model_files_downloads_directly_into_cache_dir(tmp_path: Path) -> None:
    """Big Beta 7 の取得は指定キャッシュフォルダ内の一時領域へ直接落とし、完了後に目的のファイル名へ配置する。"""

    cache_dir = tmp_path / 'voisolate-cache'
    model = roformer.RoformerSeparator.__new__(roformer.RoformerSeparator)
    model._config = roformer.ROFORMER_MODE_CONFIGS['separate']
    model._cache_dir = cache_dir

    received_calls: list[tuple[str, str, Path]] = []

    def fake_download(*, repo_id: str, filename: str, local_dir: str) -> str:
        local_dir_path = Path(local_dir)
        received_calls.append((repo_id, filename, local_dir_path))
        downloaded = local_dir_path / filename
        downloaded.write_bytes(f'payload:{filename}'.encode())
        return str(downloaded)

    with patch('voisolate.roformer.hf_hub_download', side_effect=fake_download):
        model._prepare_local_model_files()
        # 2回目は配置済みのファイルを再利用し、再取得しない
        model._prepare_local_model_files()

    assert len(received_calls) == 2
    assert all(local_dir.parent == cache_dir for _, _, local_dir in received_calls)
    assert (cache_dir / roformer.BIG_BETA7_MODEL_FILENAME).read_bytes() == b'payload:big_beta7.ckpt'
    assert (cache_dir / roformer.BIG_BETA7_CONFIG_FILENAME).read_bytes() == b'payload:big_beta7.yaml'
    # ロックファイル以外のファイルと一時ディレクトリが残らないことを確認する
    non_lock_entries = [path.name for path in cache_dir.iterdir() if not path.name.endswith('.lock')]
    assert sorted(non_lock_entries) == sorted([roformer.BIG_BETA7_MODEL_FILENAME, roformer.BIG_BETA7_CONFIG_FILENAME])


def test_prepare_local_model_files_serializes_concurrent_downloads(tmp_path: Path) -> None:
    """同じ空のキャッシュフォルダへ同時にモデル準備が走っても、各ファイルのダウンロードは1回だけで済む。"""

    cache_dir = tmp_path / 'shared-cache'
    expected_sources = [source for source, _ in roformer.ROFORMER_MODE_CONFIGS['separate'].hugging_face_files]
    started = Event()
    release = Event()
    download_calls: list[str] = []
    call_lock = threading.Lock()

    def fake_download(*, repo_id: str, filename: str, local_dir: str) -> str:
        with call_lock:
            download_calls.append(filename)
        if filename == expected_sources[0]:
            started.set()
            assert release.wait(timeout=5.0)
        downloaded = Path(local_dir) / filename
        downloaded.write_bytes(f'payload:{repo_id}:{filename}'.encode())
        return str(downloaded)

    def run_prepare() -> None:
        model = roformer.RoformerSeparator.__new__(roformer.RoformerSeparator)
        model._config = roformer.ROFORMER_MODE_CONFIGS['separate']
        model._cache_dir = cache_dir
        model._prepare_local_model_files()

    with patch('voisolate.roformer.hf_hub_download', side_effect=fake_download):
        first = threading.Thread(target=run_prepare)
        second = threading.Thread(target=run_prepare)
        first.start()
        assert started.wait(timeout=5.0)
        second.start()
        # 2本目がロック待ちに入る余裕を置いてから1本目のダウンロードを完了させる
        threading.Event().wait(0.05)
        release.set()
        first.join(timeout=5.0)
        second.join(timeout=5.0)

    assert not first.is_alive()
    assert not second.is_alive()
    assert sorted(download_calls) == sorted(expected_sources)


def test_separator_and_cli_forward_cache_dir(tmp_path: Path) -> None:
    """Python API と CLI の cache_dir 指定が内部の分離モデル初期化へそのまま伝播する。"""

    input_path = tmp_path / 'input.wav'
    output_dir = tmp_path / 'output'
    cache_dir = tmp_path / 'custom-cache'
    sf.write(input_path, np.linspace(-0.3, 0.3, 44100, dtype=np.float32), 44100, subtype='FLOAT')

    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = shutil.copyfile
        with Separator(mode='separate', cache_dir=cache_dir) as separator:
            separator.separate_file(input_path, output_dir=output_dir)
        assert model.call_args.kwargs['cache_dir'] == cache_dir

    with patch('voisolate.separator.RoformerSeparator') as model:
        model.return_value.separate_file.side_effect = shutil.copyfile
        result = CliRunner().invoke(
            app,
            ['-i', str(input_path), '-m', 'separate', '-o', str(output_dir), '-f', '--cache-dir', str(cache_dir)],
        )
        assert result.exit_code == 0, result.output
        assert model.call_args.kwargs['cache_dir'] == cache_dir


def test_without_audio_separator_model_dir_env_restores_env_and_lets_separator_use_model_file_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`AUDIO_SEPARATOR_MODEL_DIR` が未存在パスを指していても初期化中は退避され、終了後に元の値が復元される。"""

    missing_env_dir = str(tmp_path / 'does-not-exist')
    monkeypatch.setenv('AUDIO_SEPARATOR_MODEL_DIR', missing_env_dir)

    with roformer._without_audio_separator_model_dir_env():
        assert 'AUDIO_SEPARATOR_MODEL_DIR' not in os.environ
        separator_class = roformer._load_separator_class()
        separator = separator_class(
            model_file_dir=str(tmp_path / 'expected-cache'),
            output_dir=str(tmp_path / 'out'),
            info_only=True,
        )
        assert Path(separator.model_file_dir) == tmp_path / 'expected-cache'

    assert os.environ.get('AUDIO_SEPARATOR_MODEL_DIR') == missing_env_dir

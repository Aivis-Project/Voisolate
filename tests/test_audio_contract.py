"""サンプル配置、ピーク、元ファイルの保護に関する公開 API の回帰試験。"""

import errno
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import soundfile as sf
from scipy import signal
from typer.testing import CliRunner

from voisolate import Canceller, cancel, cancel_file
from voisolate.__main__ import app
from voisolate.audio import Audio, AudioSource
from voisolate.canceller import Region
from voisolate.filtering import ReferenceEstimate, ReferenceFilter
from voisolate.matching import ReferenceIndex, WaveformAlignment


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


def test_cli_report_cannot_replace_audio(tmp_path: Path) -> None:
    """JSON の保存先へ入力音声を指定したとき、処理前に拒否する。"""

    input_path = tmp_path / 'input.wav'
    output_path = tmp_path / 'output.wav'
    sf.write(input_path, np.ones(100, dtype=np.float32), 44100, subtype='FLOAT')
    original = input_path.read_bytes()
    result = CliRunner().invoke(app, [str(input_path), str(output_path), '--report', str(input_path), '--overwrite'])
    assert result.exit_code == 1
    assert input_path.read_bytes() == original
    assert output_path.exists() is False
    report_alias = tmp_path / 'report.json'
    report_alias.hardlink_to(input_path)
    result = CliRunner().invoke(app, [str(input_path), str(output_path), '--report', str(report_alias), '--overwrite'])
    assert result.exit_code == 1
    assert input_path.read_bytes() == original
    assert output_path.exists() is False


def test_file_output_without_hard_link_support(tmp_path: Path) -> None:
    """ハードリンク非対応の保存先でも出力し、既存ファイルを保持する。"""

    input_path = tmp_path / 'input.wav'
    output_path = tmp_path / 'output.wav'
    audio = np.array([[1.23, -1.5], [0.1, -0.1]], dtype=np.float32)
    sf.write(input_path, audio, 44100, subtype='FLOAT')
    with patch('voisolate.canceller.os.link', side_effect=OSError(errno.EPERM, 'Links unsupported')):
        cancel_file(input_path, output_path)
        with pytest.raises(FileExistsError):
            cancel_file(input_path, output_path)
    np.testing.assert_array_equal(sf.read(output_path, dtype='float32', always_2d=True)[0], audio)


def test_cli_reports_unreadable_audio_without_a_traceback(tmp_path: Path) -> None:
    """デコーダーの失敗を CLI のエラー表示へまとめる。"""

    input_path = tmp_path / 'broken.wav'
    input_path.write_bytes(b'not audio')
    result = CliRunner().invoke(app, [str(input_path), str(tmp_path / 'output.wav')])
    assert result.exit_code == 1
    assert '処理に失敗しました' in result.output
    assert 'Traceback' not in result.output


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
    error_ratio = np.sum(result.audio.astype(np.float64) ** 2) / np.sum(target.astype(np.float64) ** 2)
    assert 10 * np.log10(error_ratio) < -12


def test_overlapping_short_matches_end_without_a_gain_step() -> None:
    """重なった短い対応区間の片方が終わっても、減算量が急に変わらないことを確認する。"""

    sample_rate = 16000
    audio = np.full((sample_rate * 10, 1), 0.3, dtype=np.float32)

    def match(
        source: AudioSource, start: int, target: Audio, previous_region: Region | None = None
    ) -> tuple[ReferenceEstimate | None, Region]:
        """同じ成分を予測する2つの短い窓で、片方だけが途中で終わる条件を作る。"""

        if len(target) != sample_rate * 3 or start not in (0, sample_rate * 2):
            return None, Region(start, start + len(target), 'skipped', 'no_reference_match')
        stop = len(target) if start == 0 else sample_rate // 2
        prediction = np.zeros_like(target)
        prediction[:stop] = 0.3
        if stop < len(target):
            width = sample_rate // 100
            prediction[stop - width : stop, 0] *= np.linspace(1, 0, width, dtype=np.float32)
        estimate = ReferenceEstimate(prediction, 1, 1, [(0, stop)])
        region = Region(start, start + len(target), 'applied', 'validated_reference')
        return estimate, region

    with Canceller() as canceller:
        with (
            patch.object(canceller, '_index', ReferenceIndex([])),
            patch.object(canceller, '_match_window', side_effect=match),
        ):
            result = canceller.cancel(audio, sample_rate)
    assert result.audio is not None
    boundary = sample_rate * 5 // 2
    assert abs(float(result.audio[boundary, 0] - result.audio[boundary - 1, 0])) < 1e-5


@pytest.mark.parametrize('is_first_applied', [True, False])
def test_partial_final_window_keeps_continuous_overlap(is_first_applied: bool) -> None:
    """隣が見送り窓でも確認できた参照の減算量を保ち、対応の終端だけをフェードする。"""

    sample_rate = 16000
    audio = np.full((sample_rate * 6, 1), 0.3, dtype=np.float32)

    def match(
        source: AudioSource, start: int, target: Audio, previous_region: Region | None = None
    ) -> tuple[ReferenceEstimate | None, Region]:
        """隣り合う窓の片方だけで一定の参照成分が見つかる条件を作る。"""

        if (start == 0) != is_first_applied:
            return None, Region(start, start + len(target), 'skipped', 'no_reference_match')
        estimate = ReferenceEstimate(np.full_like(target, 0.3), 1, 1, [(0, len(target))])
        return estimate, Region(start, start + len(target), 'applied', 'validated_reference')

    with Canceller() as canceller, patch.object(canceller, '_match_window', side_effect=match):
        result = canceller.cancel(audio, sample_rate)
    assert result.audio is not None
    # 対応する窓だけを平均するため、重なっている見送り窓から参照成分が戻らない
    start, stop = (0.1, 4.9) if is_first_applied else (2.6, 5.9)
    assert np.max(np.abs(result.audio[round(start * sample_rate) : round(stop * sample_rate)])) < 1e-6
    # 対応の有無が切り替わる箇所は、10ms のフェードで0へ接続する
    assert float(np.max(np.abs(np.diff(result.audio, axis=0)))) <= 0.3 / (sample_rate // 100 - 1) + 1e-6


def test_zero_prediction_inside_matched_range_keeps_adjacent_cancellation() -> None:
    """対応範囲の内側で片方の予測が0になっても、隣の窓の減算量を保つ。"""

    sample_rate = 16000
    audio = np.full((sample_rate * 6, 1), 0.3, dtype=np.float32)

    def match(
        source: AudioSource, start: int, target: Audio, previous_region: Region | None = None
    ) -> tuple[ReferenceEstimate | None, Region]:
        """片方の窓だけで局所的な推定音量が0になり、対応範囲はつながっている条件を作る。"""

        prediction = np.full_like(target, 0.3)
        if start == 0:
            prediction[sample_rate * 3 :] = 0
        estimate = ReferenceEstimate(prediction, 1, 1, [(0, len(target))])
        return estimate, Region(start, start + len(target), 'applied', 'validated_reference')

    with Canceller() as canceller, patch.object(canceller, '_match_window', side_effect=match):
        result = canceller.cancel(audio, sample_rate)
    assert result.audio is not None
    # 音量推定が0になった窓の重みを外し、同じ参照を確認できた隣の窓で減算を続ける
    assert np.max(np.abs(result.audio[round(sample_rate * 3.2) : round(sample_rate * 4.8)])) < 1e-6
    # 予測の有無が切り替わる場所も、10ms のフェード内で滑らかに接続する
    assert float(np.max(np.abs(np.diff(result.audio, axis=0)))) <= 0.3 / (sample_rate // 100 - 1) + 1e-6


@pytest.mark.parametrize('is_short_search', [False, True])
def test_weak_prediction_keeps_the_better_adjacent_cancellation(is_short_search: bool) -> None:
    """通常窓と短い再検索のどちらでも、隣のよく一致する予測で参照を減らす。"""

    sample_rate = 16000
    audio = np.full((sample_rate * (5 if is_short_search else 6), 1), 0.3, dtype=np.float32)

    def match(
        source: AudioSource, start: int, target: Audio, previous_region: Region | None = None
    ) -> tuple[ReferenceEstimate | None, Region]:
        """隣接窓の片方だけで参照の予測音量が小さくなる条件を作る。"""

        # 再検索を検証する場合は、通常窓で見送り、重なる2つの短い窓だけで対応を返す
        if is_short_search is True and len(target) > sample_rate * 3:
            return None, Region(start, start + len(target), 'skipped', 'no_reference_match')
        prediction = np.full_like(target, 0.006 if start == 0 else 0.3)
        estimate = ReferenceEstimate(prediction, 1, 1, [(0, len(target))])
        return estimate, Region(start, start + len(target), 'applied', 'validated_reference')

    def keep_prediction(target: Audio, prediction: Audio, sample_rate: int) -> Audio:
        """補正済みの予測として、入力された減算成分をそのまま返す。"""

        return prediction

    # 補正済みの予測同士の重ね合わせを確認するため、音色と音量の追加推定は固定する
    with (
        Canceller() as canceller,
        patch.object(canceller, '_match_window', side_effect=match),
        patch.object(canceller, '_index', ReferenceIndex([]) if is_short_search else None),
        patch.object(ReferenceFilter, 'refine', side_effect=keep_prediction),
    ):
        result = canceller.cancel(audio, sample_rate)
    assert result.audio is not None
    # 同じ参照を十分に予測できる窓がある範囲では、弱い予測が重なっても残留を小さく保つ
    start, stop, upper = (2.2, 2.8, 0.03) if is_short_search else (3.2, 4.8, 0.02)
    assert np.max(np.abs(result.audio[round(sample_rate * start) : round(sample_rate * stop)])) < upper
    assert float(np.max(np.abs(np.diff(result.audio, axis=0)))) <= 0.3 / (sample_rate // 100 - 1) + 1e-6


def test_refined_reference_keeps_internal_range_fades() -> None:
    """音色補正で境界付近の振幅が変わっても、窓内の対応範囲へ滑らかに接続する。"""

    sample_rate = 16000
    audio = np.full((sample_rate * 5, 1), 0.3, dtype=np.float32)
    ranges = [(sample_rate, sample_rate * 4)]

    def match(
        source: AudioSource, start: int, target: Audio, previous_region: Region | None = None
    ) -> tuple[ReferenceEstimate | None, Region]:
        """窓内の途中だけで一定の参照が見つかる条件を作る。"""

        prediction = target * ReferenceFilter.envelope(len(target), sample_rate, ranges)[:, None]
        return ReferenceEstimate(prediction, 1, 1, ranges), Region(
            start, start + len(target), 'applied', 'validated_reference'
        )

    with Canceller() as canceller, patch.object(canceller, '_match_window', side_effect=match):
        result = canceller.cancel(audio, sample_rate)
    assert result.audio is not None
    # フェードの最初と最後の1サンプルで、10ms の立ち上がりより大きな段差が生じないことを確かめる
    for boundary in (sample_rate + 1, sample_rate * 4 - 1):
        assert abs(float(result.audio[boundary, 0] - result.audio[boundary - 1, 0])) <= 0.3 / (sample_rate // 100 - 1)
    assert np.array_equal(result.audio[:sample_rate], audio[:sample_rate])
    assert np.array_equal(result.audio[sample_rate * 4 :], audio[sample_rate * 4 :])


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
    inner = [region for region in result.regions if sample_rate * 2 <= region.start_sample < sample_rate * 15]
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

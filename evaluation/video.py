"""動画から抽出した代表フレームを照合し、音声とは独立した参照位置を記録する。"""

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class VideoFrames:
    """FFmpeg の rawvideo と showinfo から読み出した画像と表示時刻。"""

    times: NDArray[np.float64]
    features: NDArray[np.float32]
    deviations: NDArray[np.float32]


@dataclass(frozen=True)
class VideoCandidate:
    """入力の1枚に似た参照フレームと、その表示時刻差。"""

    reference_seconds: float
    similarity: float
    offset_seconds: float


@dataclass
class VideoMatch:
    """入力フレームの候補と、近くの複数フレームから確認できた対応の有無。"""

    input_seconds: float
    image_deviation: float
    candidates: list[VideoCandidate]
    is_supported: bool = False


@dataclass(frozen=True)
class VideoSegment:
    """同じ参照時刻差を支持する観測の範囲。"""

    first_observation_seconds: float
    last_observation_seconds: float
    offset_seconds: float
    observations: int


class VideoCorrespondence:
    """
    同じ画角の動画を小さなグレースケール画像で比較し、連続する時刻の対応を探す。

    動画のデコードと縮小は FFmpeg に任せます。
    画角が一致する動画を対象に画素値を直接比較し、単調な画像や孤立した一致を対応の根拠から外します。
    結果は音声の位置合わせを検証するための観測であり、音声の切り替わり位置を確定するものではありません。
    """

    @staticmethod
    def read(prefix: Path, width: int, height: int) -> VideoFrames:
        """
        代表フレームとその表示時刻を読み、明るさの差を除いた比較用特徴を作る。

        Args:
            prefix (Path): 同じ名前の .gray と .log を指す拡張子なしのパス
            width (int): rawvideo の横画素数
            height (int): rawvideo の縦画素数

        Returns:
            VideoFrames: 表示時刻、正規化した画像、元画像の画素値の標準偏差
        """

        frames = np.fromfile(prefix.with_suffix('.gray'), dtype=np.uint8)
        log = prefix.with_suffix('.log').read_text()
        times = np.asarray(
            [float(value) for value in re.findall(r'n:\s*\d+ pts:.*?pts_time:([-+\d.eE]+)', log)],
            dtype=np.float64,
        )
        # 指定した解像度で数えた画像数と表示時刻の数が一致することを確認してから読む
        if frames.size != len(times) * width * height or len(times) == 0:
            raise ValueError(f'Frame data and timestamps disagree: {prefix}')
        if np.any(np.diff(times) <= 0):
            raise ValueError(f'Frame timestamps must increase: {prefix}')
        images = frames.reshape(len(times), width * height).astype(np.float32)
        images -= images.mean(axis=1, keepdims=True)
        deviations = np.std(images, axis=1)
        images /= np.maximum(np.linalg.norm(images, axis=1, keepdims=True), 1e-9)
        return VideoFrames(times, images, deviations)

    @staticmethod
    def compare(reference: VideoFrames, query: VideoFrames) -> list[VideoMatch]:
        """
        各入力フレームに似た参照を記録し、時刻差が前後でも続く一致を区別する。

        Args:
            reference (VideoFrames): 基準となる参照動画
            query (VideoFrames): 抜粋などの入力動画

        Returns:
            list[VideoMatch]: 入力ごとの候補5件と、前後の一致による支持の有無
        """

        rows: list[VideoMatch] = []
        # 積行列の大きさを抑え、長い参照でも入力側は128枚ずつ照合する
        for first in range(0, len(query.times), 128):
            similarity = query.features[first : first + 128] @ reference.features.T
            similarity[:, reference.deviations < 2] = 0
            for index, scores in enumerate(similarity, start=first):
                order = np.argsort(scores)[-5:][::-1]
                candidates = [
                    VideoCandidate(
                        float(reference.times[item]),
                        float(scores[item]),
                        float(reference.times[item] - query.times[index]),
                    )
                    for item in order
                ]
                rows.append(VideoMatch(float(query.times[index]), float(query.deviations[index]), candidates))
        # 1枚の静止画の偶然の一致を採らず、近傍の少なくとも3枚で同じ時刻差を確認する
        ## 0.98 は同じ画角を直接比較する診断の閾値で、音声品質の採用条件とは別に扱う
        times = query.times
        offsets = np.asarray([row.candidates[0].offset_seconds for row in rows])
        is_clear = np.asarray([row.candidates[0].similarity >= 0.98 and row.image_deviation >= 2 for row in rows])
        for index, row in enumerate(rows):
            supported = is_clear & (np.abs(times - times[index]) <= 5) & (np.abs(offsets - offsets[index]) <= 0.084)
            row.is_supported = bool(is_clear[index] and np.count_nonzero(supported) >= 3)
        return rows

    @staticmethod
    def segments(rows: list[VideoMatch]) -> list[VideoSegment]:
        """
        前後で支持された観測を、同じ参照時刻差が続く範囲へまとめる。

        Args:
            rows (list[VideoMatch]): 入力フレームごとの比較結果

        Returns:
            list[VideoSegment]: 最初と最後の観測時刻、参照との時刻差、観測数
        """

        groups: list[list[VideoMatch]] = []
        for row in rows:
            if row.is_supported is False:
                continue
            # ワイプの混在画像を隣の場面へ割り当てず、確かな観測だけを範囲の根拠に残す
            if (
                len(groups) == 0
                or row.input_seconds - groups[-1][-1].input_seconds > 10
                or abs(row.candidates[0].offset_seconds - groups[-1][-1].candidates[0].offset_seconds) > 0.084
            ):
                groups.append([])
            groups[-1].append(row)
        return [
            VideoSegment(
                group[0].input_seconds,
                group[-1].input_seconds,
                float(np.median([row.candidates[0].offset_seconds for row in group])),
                len(group),
            )
            for group in groups
        ]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-prefix', type=Path, required=True)
    parser.add_argument('--input-prefix', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--width', type=int, default=64)
    parser.add_argument('--height', type=int, default=36)
    args = parser.parse_args()
    reference = VideoCorrespondence.read(args.reference_prefix, args.width, args.height)
    query = VideoCorrespondence.read(args.input_prefix, args.width, args.height)
    rows = VideoCorrespondence.compare(reference, query)
    report = {
        'reference_prefix': str(args.reference_prefix),
        'input_prefix': str(args.input_prefix),
        'width': args.width,
        'height': args.height,
        'reference_frames': len(reference.times),
        'input_frames': len(query.times),
        'supported_frames': sum(row.is_supported for row in rows),
        'segments': [asdict(segment) for segment in VideoCorrespondence.segments(rows)],
        'frames': [asdict(row) for row in rows],
    }
    # 元画像と時刻列を保持し、未対応の入力も含めて後続の確認へ渡す
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({key: value for key, value in report.items() if key != 'frames'}, ensure_ascii=False))

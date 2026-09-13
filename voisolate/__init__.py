"""参照音源に対応する成分を取り除く、オフラインの音声減算ライブラリ。"""

from voisolate.canceller import CancellationResult, Canceller, Region, cancel, cancel_file


__all__ = ['CancellationResult', 'Canceller', 'Region', 'cancel', 'cancel_file']

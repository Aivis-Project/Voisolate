"""参照音源による減算と分離モデルを組み合わせる、オフラインの声抽出ライブラリ。"""

from voisolate.audio import ReferenceTracks
from voisolate.canceller import CancellationResult, Canceller, Region, cancel, cancel_file
from voisolate.separator import SeparationMode, SeparationResult, Separator, separate, separate_file


__all__ = [
    'CancellationResult',
    'Canceller',
    'ReferenceTracks',
    'Region',
    'SeparationMode',
    'SeparationResult',
    'Separator',
    'cancel',
    'cancel_file',
    'separate',
    'separate_file',
]

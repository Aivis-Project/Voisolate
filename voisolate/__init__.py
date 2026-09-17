"""参照音源による減算と分離モデルを組み合わせる、オフラインの声抽出ライブラリ。"""

import logging

from voisolate.audio import ReferenceTracks
from voisolate.canceller import CancellationResult, Canceller, Region, cancel, cancel_file
from voisolate.progress import DetailedProgressCallback, ProgressUpdate
from voisolate.separator import (
    SeparationMode,
    SeparationResult,
    Separator,
    Stem,
    is_processed_audio,
    output_path_for,
    read_voisolate_tags,
    separate,
    separate_file,
)


# ライブラリは標準出力と標準エラーへ直接書かず、進捗はコールバック、ログは voisolate と audio_separator のロガーへ流す
## 出力先の設定は利用側のアプリケーションに任せる
logging.getLogger('voisolate').addHandler(logging.NullHandler())
logging.getLogger('audio_separator').addHandler(logging.NullHandler())

__all__ = [
    'CancellationResult',
    'Canceller',
    'DetailedProgressCallback',
    'ProgressUpdate',
    'ReferenceTracks',
    'Region',
    'SeparationMode',
    'SeparationResult',
    'Separator',
    'Stem',
    'cancel',
    'cancel_file',
    'is_processed_audio',
    'output_path_for',
    'read_voisolate_tags',
    'separate',
    'separate_file',
]

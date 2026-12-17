"""参照音源による減算と分離モデルを組み合わせる、オフラインの声抽出ライブラリ。"""

import logging
import tomllib
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _load_version() -> str:
    """
    pyproject.toml またはインストール済みメタデータから製品バージョンを取得する。

    Returns:
        str: 製品バージョン文字列
    """

    pyproject_path = Path(__file__).resolve().parent.parent / 'pyproject.toml'
    if pyproject_path.is_file():
        data = tomllib.loads(pyproject_path.read_text(encoding='utf-8'))
        project_section = data.get('project')
        if isinstance(project_section, dict):
            project_version = project_section.get('version')
            if isinstance(project_version, str):
                return project_version
    try:
        return version('voisolate')
    except PackageNotFoundError:
        return '1.0.0'


VERSION = _load_version()
__version__ = VERSION

from voisolate.audio import ReferenceTracks  # noqa: E402
from voisolate.canceller import CancellationResult, Canceller, Region, cancel, cancel_file  # noqa: E402
from voisolate.progress import DetailedProgressCallback, ProgressUpdate  # noqa: E402
from voisolate.separator import (  # noqa: E402
    SeparationMode,
    SeparationResult,
    Separator,
    Stem,
    separate,
    separate_file,
)
from voisolate.utils import (  # noqa: E402
    is_processed_audio,
    output_path_for,
    read_voisolate_tags,
)


# ライブラリは標準出力と標準エラーへ直接書かず、進捗はコールバック、ログは voisolate と audio_separator のロガーへ流す
## 出力先の設定は利用側のアプリケーションに任せる
logging.getLogger('voisolate').addHandler(logging.NullHandler())
logging.getLogger('audio_separator').addHandler(logging.NullHandler())

__all__ = [
    'VERSION',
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

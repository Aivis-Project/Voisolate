"""音声処理の実際の完了数を、表示方法に依存せず通知する。"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal


type ProgressStage = Literal[
    'references', 'decode', 'search', 'align', 'subtract', 'separate', 'denoise', 'ensemble', 'save'
]


@dataclass(frozen=True, slots=True)
class ProgressUpdate:
    """
    1工程、またはその中の処理の完了数。

    総数が分からない処理は total を None とし、完了時だけ status を completed にします。
    step がある通知は工程内の詳細を表し、その完了は工程全体の完了とは区別します。

    Attributes:
        stage (ProgressStage): 参照準備、検索、推論などの工程
        completed (int): 実際に完了した処理数
        total (int | None): この処理の総数 (未確定なら None)
        unit (str): windows、chunks、samples など、処理数の単位
        step (str): 工程内で現在行っている処理 (工程全体の通知なら空文字列)
        detail (str): 入力名、参照名、処理位置などの補足
        status (Literal['running', 'completed', 'skipped']): 処理中、完了、対象外の区別
    """

    stage: ProgressStage
    completed: int = 0
    total: int | None = None
    unit: str = 'items'
    step: str = ''
    detail: str = ''
    status: Literal['running', 'completed', 'skipped'] = 'running'


type DetailedProgressCallback = Callable[[ProgressUpdate], None]


def report_progress(callback: DetailedProgressCallback | None, update: ProgressUpdate) -> None:
    """
    詳細通知が指定されている場合に、実処理の進捗を渡す。

    Args:
        callback (DetailedProgressCallback | None): 進捗通知先
        update (ProgressUpdate): 完了数と処理状態
    """

    if callback is not None:
        callback(update)

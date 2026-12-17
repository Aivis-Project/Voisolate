"""Voisolate のコマンドラインインターフェース。"""

import logging
import time
from collections.abc import Iterable
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Annotated, ClassVar

import typer
from huggingface_hub.utils import disable_progress_bars
from rich.console import Console, Group
from rich.live import Live
from rich.progress_bar import ProgressBar
from rich.rule import Rule
from rich.spinner import Spinner
from rich.table import Table
from rich.text import Text

from voisolate import (
    VERSION,
    ProgressUpdate,
    SeparationMode,
    Separator,
    Stem,
    is_processed_audio,
    output_path_for,
)
from voisolate.progress import ProgressStage
from voisolate.utils import work_directory_for


app = typer.Typer(
    help=(
        'Extract vocals from audio as cleanly as possible. Point it at files or folders; the defaults are tuned so no further options are needed. '
        'If you have the original recordings of music or speech mixed into the input, pass them with --reference and they are cancelled before the models run.'
    ),
)
console = Console()


class _ConsoleLogHandler(logging.Handler):
    """ライブラリのログを進捗表示を崩さずに出す。"""

    def emit(self, record: logging.LogRecord) -> None:
        console.print(f'{record.levelname}: {record.getMessage()}', markup=False, highlight=False)


def _configure_logging() -> None:
    """
    ライブラリ、audio-separator、Hugging Face Hub のログのうち ERROR 以上だけを表示し、モデル取得の進捗バーを止める。

    audio-separator の WARNING (「Using soundfile for writing」など) や Hub の認証なしの注意は動作に影響しないので表示しない。
    """

    handler = _ConsoleLogHandler(level=logging.ERROR)
    for name in ('voisolate', 'audio_separator', 'huggingface_hub'):
        logger = logging.getLogger(name)
        if not any(isinstance(existing, _ConsoleLogHandler) for existing in logger.handlers):
            logger.addHandler(handler)
        # 利用側がルートロガーを設定している環境でも、CLI の表示と二重に出ないようにする
        logger.propagate = False
    disable_progress_bars()


MEDIA_EXTENSIONS = {
    '.wav',
    '.wave',
    '.flac',
    '.mp3',
    '.m4a',
    '.aac',
    '.ogg',
    '.oga',
    '.opus',
    '.aif',
    '.aiff',
    '.wma',
    '.mp4',
    '.mkv',
    '.mka',
    '.webm',
    '.mov',
    '.avi',
    '.ts',
    '.m2ts',
    '.mts',
    '.mpg',
    '.mpeg',
    '.ac3',
    '.eac3',
    '.dts',
    '.caf',
}


class CLIProgress:
    """工程別の実処理数を表示し、保存先と結果を端末の履歴へ残す。"""

    LABELS: ClassVar[dict[ProgressStage, str]] = {
        'references': 'Prepare references',
        'decode': 'Decode input',
        'search': 'Search references',
        'align': 'Align references',
        'subtract': 'Subtract references',
        'separate': 'Big Beta 7',
        'denoise': 'Bleed Suppressor',
        'ensemble': 'Combine vocals',
        'save': 'Save outputs',
    }
    STATUS: ClassVar[dict[str, tuple[str, str]]] = {
        'running': ('RUN:', 'bold cyan'),
        'completed': ('DONE:', 'green'),
        'skipped': ('SKIP:', 'yellow'),
        'failed': ('FAIL:', 'bold red'),
        'cancelled': ('STOP:', 'yellow'),
        'waiting': ('WAIT:', 'dim'),
    }

    def __init__(self, mode: SeparationMode, stem: Stem, references: int, files: int) -> None:
        """
        選択された処理に必要な工程を、実行順に表示する。

        Args:
            mode (SeparationMode): 今回の処理モード
            stem (Stem): 保存する音声の種類
            references (int): 参照ファイルの件数
            files (int): 起動時に確定した入力の件数
        """

        # モードと参照指定から、この実行に含まれる工程を並べる
        self.stages: list[ProgressStage] = ['decode']
        if references:
            self.stages = ['references', 'decode', 'search', 'align', 'subtract']
        if mode in (SeparationMode.Separate, SeparationMode.Ensemble):
            self.stages.append('separate')
        if mode in (SeparationMode.Denoise, SeparationMode.Ensemble):
            self.stages.append('denoise')
        if mode is SeparationMode.Ensemble:
            self.stages.append('ensemble')
        self.stages.append('save')
        # ファイルごとの工程表示と、バッチ全体の結果を分けて保持する
        self.files = files
        self.completed = 0
        self.succeeded = 0
        self.skipped = 0
        self.failed = 0
        self.started = time.monotonic()
        self.updates: dict[ProgressStage, ProgressUpdate] = {}
        self.details: dict[ProgressStage, ProgressUpdate] = {}
        self.logged: dict[ProgressStage, tuple[str, float, float]] = {}
        self.input_detail = ''
        self.outcome: str | None = None
        self.live = Live(console=console, get_renderable=self.render, refresh_per_second=8, transient=True)
        # 実行条件は画面更新の外へ出し、端末の履歴にも残す
        console.print(Rule(f'Voisolate {VERSION}', style='bold cyan'))
        settings = Table.grid(padding=(0, 2))
        settings.add_column(style='bold')
        settings.add_column()
        settings.add_row('Mode:', mode.value)
        settings.add_row(
            'Output:', f'{"Subtracted audio" if mode is SeparationMode.Subtract else stem.value} · 24-bit FLAC'
        )
        settings.add_row('References:', f'{references} files')
        console.print(settings)

    def start_file(self, path: Path, index: int) -> None:
        """
        次のファイルの工程を初期化し、ファイル間を横罫線で区切る。

        Args:
            path (Path): 現在の入力ファイル
            index (int): 全入力の中での順番 (1から開始)
        """

        self.updates.clear()
        self.details.clear()
        self.logged.clear()
        self.input_detail = ''
        self.outcome = None
        self.started = time.monotonic()
        console.print(Rule(Text(f'File {index} of {self.files}: {path.name}'), style='cyan'))

    def update(self, update: ProgressUpdate) -> None:
        """
        計算側から届いた完了数を保持し、保存先とログを必要な間隔で出す。

        Args:
            update (ProgressUpdate): 工程または工程内の処理の実際の完了数
        """

        # 工程内の完了通知は補足欄だけへ反映し、工程全体の完了と区別する
        if update.step:
            current = self.updates.get(update.stage)
            if current is not None and current.status in ('completed', 'skipped'):
                return
            self.details[update.stage] = update
            self.updates.setdefault(update.stage, ProgressUpdate(update.stage))
        else:
            previous = self.updates.get(update.stage)
            # 工程完了だけの通知でも、最後に確認したチャンク数を表示に残す
            if update.status == 'completed' and update.total is None and previous is not None:
                update = replace(update, completed=previous.completed, total=previous.total, unit=previous.unit)
            self.updates[update.stage] = update
            if update.stage == 'decode' and update.status == 'completed':
                self.input_detail = update.detail
            if update.detail or update.status != 'running':
                self.details.pop(update.stage, None)
        # 保存完了の通知は完成ファイルの配置後に届くため、その時点で保存先を案内する
        if update.stage == 'save' and update.step == 'Write FLAC' and update.status == 'completed':
            console.print(Text(f'Saved: {update.detail}', style='green'))

        # リダイレクト先には上書き描画を送らず、工程の変化と実際の進捗を間引いて記録する
        if console.is_terminal is False:
            now = time.monotonic()
            fraction = update.completed / update.total if update.total else 0.0
            previous_status, previous_fraction, logged_at = self.logged.get(update.stage, ('', -1.0, 0.0))
            should_log = (
                not update.step and (update.status != previous_status or fraction >= previous_fraction + 0.1)
            ) or now - logged_at >= 10
            if should_log:
                label, _ = self.STATUS[update.status]
                amount = (
                    f'{update.completed:,}/{update.total:,} {update.unit}'
                    if update.total is not None
                    else update.detail
                )
                if update.total is None and update.unit == 'microseconds':
                    amount = f'{update.completed / 1_000_000:.2f}s decoded'
                description = f'{update.step}: {amount}' if update.step else amount
                console.print(f'{label} {self.LABELS[update.stage]} · {description}', markup=False)
                self.logged[update.stage] = (update.status, fraction, now)

    def finish_file(self, outcome: str) -> None:
        """
        成功、スキップ、失敗を別々に集計して、ファイルの完了表示を確定する。

        Args:
            outcome (str): completed、skipped、failed、cancelled のいずれか
        """

        self.outcome = outcome
        self.completed += 1
        self.succeeded += int(outcome == 'completed')
        self.skipped += int(outcome == 'skipped')
        self.failed += int(outcome == 'failed')
        if console.is_terminal:
            self.live.refresh()
            console.print(self.render())

    def render(self) -> Group:
        """
        現在の工程と全体の完了件数を、端末の幅に合わせて組み立てる。

        Returns:
            Group: 工程一覧、実処理数の補足、ファイルの集計と経過時間
        """

        # 状態と数値の幅を固定し、残った端末幅を進捗バーへ割り当てる
        table = Table.grid(expand=True, padding=(0, 1))
        table.add_column(width=5)
        table.add_column(width=24)
        table.add_column(ratio=1)
        table.add_column(width=7, justify='right')
        table.add_column(width=19, justify='right')
        active_detail: ProgressUpdate | None = None
        for stage in self.stages:
            update = self.updates.get(stage)
            status = update.status if update is not None else 'waiting'
            if status == 'running' and self.outcome in ('failed', 'skipped', 'cancelled'):
                status = self.outcome
            label, style = self.STATUS[status]
            percent = ''
            count = ''
            bar: ProgressBar | Spinner | Text = Text('')
            # 総数が既知の処理は割合を示し、未知の処理は実行中の表示だけを更新する
            if update is not None and status in ('running', 'completed'):
                if update.total:
                    percent = (
                        f'{min(100.0 if status == "completed" else 99.9, update.completed / update.total * 100):.1f}%'
                    )
                    bar = ProgressBar(
                        total=update.total, completed=update.completed, complete_style='cyan', finished_style='green'
                    )
                    count = f'{update.completed:,}/{update.total:,} {update.unit}'
                elif status == 'completed':
                    percent = '100.0%'
                    bar = ProgressBar(total=1, completed=1, finished_style='green')
                else:
                    bar = Spinner('dots', style='cyan')
                    count = f'{update.completed / 1_000_000:.1f}s decoded' if update.unit == 'microseconds' else ''
            table.add_row(
                Text(label, style=style),
                Text(self.LABELS[stage], style=style),
                bar,
                Text(percent),
                Text(count, style='dim'),
            )
            if status == 'running':
                active_detail = self.details.get(stage) or update

        # 主工程の下に、候補数やチャンク数など、現在の処理を説明する数値を出す
        detail_table = Table.grid(expand=True, padding=(0, 1))
        detail_table.add_column(ratio=1, no_wrap=True, overflow='ellipsis')
        detail_table.add_column(width=7, justify='right')
        if active_detail is not None:
            detail = active_detail
            description = detail.step or detail.detail
            percent = ''
            if detail.step and detail.total:
                description += f': {detail.completed:,}/{detail.total:,} {detail.unit}'
                percent = f'{min(100.0 if detail.status == "completed" else 99.9, detail.completed / detail.total * 100):.1f}%'
            elif detail.unit == 'microseconds':
                description += f': {detail.completed / 1_000_000:.2f}s decoded'
            detail_table.add_row(
                Text(f'       {description}', style='cyan', no_wrap=True, overflow='ellipsis'), Text(percent)
            )
            detail_table.add_row(
                Text(
                    f'       {detail.detail}' if detail.step and detail.detail else '',
                    style='dim',
                    no_wrap=True,
                    overflow='ellipsis',
                ),
                Text(''),
            )
        else:
            detail_table.add_row(Text(''), Text(''))
            detail_table.add_row(Text(''), Text(''))
        # 入力情報と工程内の補足を固定した行へ置き、更新で描画領域の高さが変わらないようにする
        input_info = Text(
            f'Input: {self.input_detail}' if self.input_detail else 'Input:',
            style='dim',
            no_wrap=True,
            overflow='ellipsis',
        )
        elapsed = int(time.monotonic() - self.started)
        summary = Text(
            f'Files: {self.completed}/{self.files}   Succeeded: {self.succeeded}   Skipped: {self.skipped}   Failed: {self.failed}'
        )
        return Group(
            input_info,
            table,
            detail_table,
            Rule(style='dim'),
            summary,
            Text(f'Elapsed: {elapsed // 3600:02}:{elapsed // 60 % 60:02}:{elapsed % 60:02}', style='dim'),
        )


def _expand_inputs(paths: Iterable[Path]) -> list[Path]:
    """入力ファイルとフォルダを起動時に一度だけ展開する。"""

    expanded: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        if path.is_dir():
            candidates = sorted(
                child for child in path.iterdir() if child.is_file() and child.suffix.lower() in MEDIA_EXTENSIONS
            )
        else:
            candidates = [path]
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            expanded.append(resolved)
    return expanded


def _expand_references(paths: Iterable[Path], inputs: set[Path]) -> list[Path]:
    """参照ファイルとフォルダを重複なく展開する。"""

    references: list[Path] = []
    seen: set[Path] = set()
    for path in paths:
        candidates = (
            sorted(child for child in path.iterdir() if child.is_file() and child.suffix.lower() in MEDIA_EXTENSIONS)
            if path.is_dir()
            else [path]
        )
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in inputs or resolved in seen:
                continue
            if any(
                candidate.exists() and input_path.exists() and candidate.samefile(input_path) for input_path in inputs
            ):
                continue
            if any(
                candidate.exists() and existing.exists() and candidate.samefile(existing) for existing in references
            ):
                continue
            seen.add(resolved)
            references.append(resolved)
    return references


def _expected_outputs(input_path: Path, mode: SeparationMode, stem: Stem, output_dir: Path | None) -> list[Path]:
    if mode is SeparationMode.Subtract:
        return [output_path_for(input_path, mode, Stem.Vocals, output_dir)]
    if stem is Stem.Both:
        return [
            output_path_for(input_path, mode, Stem.Vocals, output_dir),
            output_path_for(input_path, mode, Stem.Inst, output_dir),
        ]
    return [output_path_for(input_path, mode, stem, output_dir)]


def _print_resume_hint(input_path: Path, mode: SeparationMode, output_dir: Path | None) -> None:
    """
    完成した工程の音声が残っていれば、同じコマンドの再実行でそこから続けられることを案内する。

    Args:
        input_path (Path): 処理を終えられなかった入力
        mode (SeparationMode): 今回の処理モード
        output_dir (Path | None): 出力先フォルダ (入力の隣なら None)
    """

    work = work_directory_for(input_path, mode, output_dir)
    if any(work.glob('*.wav')):
        console.print(
            f'Completed stages were kept in {work}; run the same command again to resume from them.', markup=False
        )


@app.command(help='Extract vocals from files or folders and save them as tagged 24-bit FLAC files next to the inputs.')
def main(
    input_paths: Annotated[
        list[Path],
        typer.Option(
            '--input',
            '-i',
            help='Audio file or folder to process. Repeatable. Folders are scanned one level deep; files already produced by Voisolate are skipped.',
            exists=True,
            readable=True,
        ),
    ],
    mode: Annotated[
        SeparationMode,
        typer.Option(
            '--mode',
            '-m',
            help=(
                'ensemble (default): source separation + noise suppression, i.e. run Big Beta 7 and Bleed Suppressor on the same input and combine their outputs to extract vocals as cleanly as possible. '
                'separate: Big Beta 7 only, faster. denoise: Bleed Suppressor only, for clear speech with some noise or bleed. '
                'subtract: cancel the matched --reference audio only, without any model.'
            ),
        ),
    ] = SeparationMode.Ensemble,
    references: Annotated[
        list[Path] | None,
        typer.Option(
            '--reference',
            '-r',
            help='Original recording of music or program audio that may play inside the input and should be cancelled before the models run. File or folder, repeatable. Optional for model modes, required for subtract.',
            exists=True,
            readable=True,
        ),
    ] = None,
    stem: Annotated[
        Stem,
        typer.Option(
            '--stem', help='What to save: vocals only (default), inst (the input minus the extracted vocals), or both.'
        ),
    ] = Stem.Vocals,
    force: Annotated[
        bool, typer.Option('--force', '-f', help='Regenerate outputs that already exist from the original audio.')
    ] = False,
    reprocess: Annotated[
        bool,
        typer.Option(
            '--reprocess',
            help='Also accept files Voisolate already produced as inputs and apply the mode again, saving a new file next to them.',
        ),
    ] = False,
    keep_intermediate: Annotated[
        bool,
        typer.Option(
            '--keep-intermediate',
            help='Also save the audio after each stage (subtract, separate, denoise) next to the final output.',
        ),
    ] = False,
    match_input_format: Annotated[
        bool,
        typer.Option(
            '--match-input-format',
            help='Convert the output back to the input sample rate and channel count (audio lost in processing is not recovered).',
        ),
    ] = False,
    output: Annotated[
        Path | None,
        typer.Option(
            '--output',
            '-o',
            help='Folder for all outputs. Default: next to each input file.',
            file_okay=False,
            dir_okay=True,
        ),
    ] = None,
    cache_dir: Annotated[
        Path | None,
        typer.Option(
            '--cache-dir',
            help='Folder for cached model weights. Default: VOISOLATE_CACHE_DIR or ~/.cache/voisolate.',
            file_okay=False,
            dir_okay=True,
        ),
    ] = None,
) -> None:
    """
    音声ファイルまたはフォルダから声を抽出し、専用タグ付きの 24-bit FLAC へ保存する。

    Args:
        input_paths (list[Path]): 処理対象の音声ファイルまたはフォルダ
        mode (SeparationMode): 声の抽出に使う処理方式
        references (list[Path] | None): 先に減算する参照ファイルまたはフォルダ
        stem (Stem): 保存する音声の種類
        force (bool): 既存の出力を作り直すか
        reprocess (bool): Voisolate の生成物も処理対象に含めるか
        keep_intermediate (bool): 各工程の音声も保存するか
        match_input_format (bool): 入力のサンプルレートとチャンネル数へ戻すか
        output (Path | None): すべての出力を保存するフォルダ
        cache_dir (Path | None): 分離モデルの重みを保存するキャッシュフォルダ
    """

    if mode is SeparationMode.Subtract and not references:
        console.print('[red]subtract requires at least one --reference.[/red]')
        raise typer.Exit(1)
    if mode is SeparationMode.Subtract and stem is not Stem.Vocals:
        console.print('[yellow]--stem is ignored for subtract.[/yellow]')
    if mode is SeparationMode.Subtract and match_input_format:
        console.print('[yellow]--match-input-format is ignored for subtract.[/yellow]')
    inputs = _expand_inputs(input_paths)
    if not inputs:
        console.print('[red]No audio files were found.[/red]')
        raise typer.Exit(1)
    input_set = set(inputs)
    reference_paths = _expand_references(references or (), input_set)
    if references and any(
        path.is_dir()
        and not any(
            child.is_file() and child.suffix.lower() in MEDIA_EXTENSIONS and child.resolve() not in input_set
            for child in path.iterdir()
        )
        for path in references
    ):
        console.print('[red]No audio or video files were found directly in the reference folder.[/red]')
        raise typer.Exit(1)
    if mode is SeparationMode.Subtract and not reference_paths:
        console.print('[red]subtract requires at least one reference file.[/red]')
        raise typer.Exit(1)
    output_dir = output.resolve() if output is not None else None
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    seen_outputs: set[Path] = set()
    for input_path in inputs:
        paths = _expected_outputs(input_path, mode, stem, output_dir)
        if any(path in seen_outputs for path in paths):
            console.print(f'[red]Output collision detected for {input_path}.[/red]')
            raise typer.Exit(1)
        seen_outputs.update(paths)
    failures: list[tuple[Path, str]] = []
    skipped = 0
    succeeded = 0
    _configure_logging()
    progress = CLIProgress(mode, stem, len(reference_paths), len(inputs))

    with progress.live if console.is_terminal else nullcontext():
        with Separator(
            mode=mode,
            references=reference_paths,
            cache_dir=cache_dir,
            on_progress_detail=progress.update,
        ) as separator:
            for index, input_path in enumerate(inputs, 1):
                progress.start_file(input_path, index)
                if is_processed_audio(input_path) and not reprocess:
                    console.print(f'Skipped: {input_path} (already processed; use --reprocess)', markup=False)
                    skipped += 1
                    progress.finish_file('skipped')
                    continue
                expected = _expected_outputs(input_path, mode, stem, output_dir)
                if all(path.exists() for path in expected) and not force:
                    console.print(f'Skipped: {input_path} (output exists; use --force)', markup=False)
                    skipped += 1
                    progress.finish_file('skipped')
                    continue
                try:
                    result = separator.separate_file(
                        input_path,
                        expected[0],
                        overwrite=force,
                        should_match_input_format=match_input_format,
                        stem=stem,
                        output_dir=output_dir,
                        keep_intermediate=keep_intermediate,
                    )
                    if references and mode is not SeparationMode.Subtract and not result.reference_applied:
                        console.print(f'WARNING: no reference matched for {input_path}; model extraction continued')
                    succeeded += 1
                    progress.finish_file('completed')
                except ValueError as exception:
                    if mode is SeparationMode.Subtract and 'No reference matched' in str(exception):
                        console.print(f'WARNING: no reference matched; skipped {input_path}')
                        skipped += 1
                        progress.finish_file('skipped')
                    else:
                        failures.append((input_path, str(exception)))
                        progress.finish_file('failed')
                        _print_resume_hint(input_path, mode, output_dir)
                except Exception as exception:
                    failures.append((input_path, str(exception)))
                    progress.finish_file('failed')
                    _print_resume_hint(input_path, mode, output_dir)
                except KeyboardInterrupt:
                    progress.finish_file('cancelled')
                    _print_resume_hint(input_path, mode, output_dir)
                    raise
    console.print(Rule('Processing finished', style='cyan'))
    console.print(f'Completed: {succeeded}, skipped: {skipped}, failed: {len(failures)}')
    if failures:
        for path, reason in failures:
            console.print(f'Failed to process {path}: {reason}')
        raise typer.Exit(1)


if __name__ == '__main__':
    app()

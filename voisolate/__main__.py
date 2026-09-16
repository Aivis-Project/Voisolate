"""Voisolate のコマンドラインインターフェース。"""

from collections.abc import Iterable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.progress import Progress

from voisolate import SeparationMode, Separator, Stem, is_processed_audio, output_path_for


app = typer.Typer(
    help=(
        'Extract vocals from audio as cleanly as possible. Point it at files or folders; the defaults are tuned so no further options are needed. '
        'If you have the original recordings of music or speech mixed into the input, pass them with --reference and they are cancelled before the models run.'
    ),
)
console = Console()

MEDIA_EXTENSIONS = {
    '.wav', '.wave', '.flac', '.mp3', '.m4a', '.aac', '.ogg', '.oga', '.opus', '.aif', '.aiff', '.wma',
    '.mp4', '.mkv', '.mka', '.webm', '.mov', '.avi', '.ts', '.m2ts', '.mts', '.mpg', '.mpeg', '.ac3',
    '.eac3', '.dts', '.caf',
}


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
            if any(candidate.exists() and input_path.exists() and candidate.samefile(input_path) for input_path in inputs):
                continue
            if any(candidate.exists() and existing.exists() and candidate.samefile(existing) for existing in references):
                continue
            seen.add(resolved)
            references.append(resolved)
    return references


def _expected_outputs(input_path: Path, mode: SeparationMode, stem: Stem, output_dir: Path | None) -> list[Path]:
    if mode is SeparationMode.Subtract:
        return [output_path_for(input_path, mode, Stem.Vocals, output_dir)]
    if stem is Stem.Both:
        return [output_path_for(input_path, mode, Stem.Vocals, output_dir), output_path_for(input_path, mode, Stem.Inst, output_dir)]
    return [output_path_for(input_path, mode, stem, output_dir)]


@app.command(help='Extract vocals from files or folders and save them as tagged 24-bit FLAC files next to the inputs.')
def main(
    input_paths: Annotated[list[Path], typer.Option('--input', '-i', help='Audio file or folder to process. Repeatable. Folders are scanned one level deep; files already produced by Voisolate are skipped.', exists=True, readable=True)],
    mode: Annotated[SeparationMode, typer.Option('--mode', '-m', help=(
                'ensemble (default): source separation + noise suppression, i.e. run Big Beta 7 and Bleed Suppressor on the same input and combine their outputs to extract vocals as cleanly as possible. '
                'separate: Big Beta 7 only, faster. denoise: Bleed Suppressor only, for clear speech with some noise or bleed. '
                'subtract: cancel the matched --reference audio only, without any model.'
            ),)] = SeparationMode.Ensemble,
    references: Annotated[list[Path] | None, typer.Option('--reference', '-r', help='Original recording of music or program audio that may play inside the input and should be cancelled before the models run. File or folder, repeatable. Optional for model modes, required for subtract.', exists=True, readable=True)] = None,
    stem: Annotated[Stem, typer.Option('--stem', help='What to save: vocals only (default), inst (the input minus the extracted vocals), or both.')] = Stem.Vocals,
    force: Annotated[bool, typer.Option('--force', '-f', help='Regenerate outputs that already exist from the original audio.')] = False,
    reprocess: Annotated[bool, typer.Option('--reprocess', help='Also accept files Voisolate already produced as inputs and apply the mode again, saving a new file next to them.')] = False,
    keep_intermediate: Annotated[bool, typer.Option('--keep-intermediate', help='Also save the audio after each stage (subtract, separate, denoise) next to the final output.')] = False,
    match_input_format: Annotated[bool, typer.Option('--match-input-format', help='Convert the output back to the input sample rate and channel count (audio lost in processing is not recovered).')] = False,
    output: Annotated[Path | None, typer.Option('--output', '-o', help='Folder for all outputs. Default: next to each input file.', file_okay=False, dir_okay=True)] = None,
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
    if references and any(path.is_dir() and not any(child.is_file() and child.suffix.lower() in MEDIA_EXTENSIONS and child.resolve() not in input_set for child in path.iterdir()) for path in references):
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
    progress = Progress()
    task_id = progress.add_task(f'Files 0/{len(inputs)}', total=len(inputs))

    def report(stage: str, filename: str) -> None:
        progress.console.print(f'{filename}: {stage}')

    with progress:
        with Separator(mode=mode, references=reference_paths, on_progress=report) as separator:
            for index, input_path in enumerate(inputs, 1):
                progress.update(task_id, description=f'Files {index}/{len(inputs)}')
                if is_processed_audio(input_path) and not reprocess:
                    console.print(f'Skipped {input_path} (already processed; use --reprocess)')
                    skipped += 1
                    progress.advance(task_id)
                    continue
                expected = _expected_outputs(input_path, mode, stem, output_dir)
                if all(path.exists() for path in expected) and not force:
                    console.print(f'Skipped {input_path} (output exists; use --force)')
                    skipped += 1
                    progress.advance(task_id)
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
                except ValueError as exception:
                    if mode is SeparationMode.Subtract and 'No reference matched' in str(exception):
                        console.print(f'WARNING: no reference matched; skipped {input_path}')
                        skipped += 1
                    else:
                        failures.append((input_path, str(exception)))
                except Exception as exception:
                    failures.append((input_path, str(exception)))
                progress.advance(task_id)
    console.print(f'Completed: {succeeded}, skipped: {skipped}, failed: {len(failures)}')
    if failures:
        for path, reason in failures:
            console.print(f'Failed to process {path}: {reason}')
        raise typer.Exit(1)


if __name__ == '__main__':
    app()

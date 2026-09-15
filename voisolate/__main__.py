import json
import subprocess
from pathlib import Path
from typing import Annotated

import soundfile as sf
import typer

from voisolate import Canceller


app = typer.Typer(help='参照音源に対応する成分を減算し、元のレートと長さの float32 WAV を保存します。')


@app.command()
def main(
    input_path: Annotated[Path, typer.Argument(help='処理対象の音声ファイル')],
    output_path: Annotated[Path, typer.Argument(help='出力 WAV の保存先')],
    reference: Annotated[
        list[Path] | None, typer.Option('--reference', '-r', help='参照音源。複数回指定できます')
    ] = None,
    report: Annotated[Path | None, typer.Option(help='対応区間と処理結果を保存する JSON')] = None,
    overwrite: Annotated[bool, typer.Option(help='既存の出力ファイルを置き換える')] = False,
    filter_taps: Annotated[int, typer.Option(help='参照位置の配合を推定する区間長の基準サンプル数 (通常は64)')] = 64,
    is_aggressive: Annotated[
        bool, typer.Option('--aggressive', help='残す声への影響を許容し、参照音の除去を優先する')
    ] = False,
) -> None:
    """
    音声を減算処理し、保存先と適用件数を表示する。

    Args:
        input_path (Path): 処理対象の音声
        output_path (Path): WAV の保存先
        reference (list[Path] | None): 参照ファイルの一覧
        report (Path | None): 任意の処理情報の保存先
        overwrite (bool): 既存出力を置き換えるか
        filter_taps (int): 参照位置の配合を推定する区間長の基準サンプル数
        is_aggressive (bool): 残す声への影響を許容し、参照成分の除去を優先するか
    """

    try:
        # 処理情報の保存先も先に確認し、音声や参照を JSON で上書きする指定を拒否する
        if report is not None:
            protected_paths = [
                input_path.resolve(),
                output_path.resolve(),
                *(path.resolve() for path in reference or ()),
            ]
            if report.resolve() in protected_paths or (
                report.exists() and any(path.exists() and report.samefile(path) for path in protected_paths)
            ):
                raise ValueError('処理情報の保存先には、入力・出力・参照音声とは別のパスを指定してください。')
            if report.exists() and overwrite is False:
                raise FileExistsError(report)
        with Canceller(reference or (), filter_taps=filter_taps, is_aggressive=is_aggressive) as canceller:
            result = canceller.cancel_file(input_path, output_path, overwrite=overwrite)
        if report is not None:
            report.parent.mkdir(parents=True, exist_ok=True)
            with report.open('w' if overwrite else 'x', encoding='utf-8') as file:
                file.write(json.dumps(result.metadata(), ensure_ascii=False, indent=2) + '\n')
    except (OSError, ValueError, sf.SoundFileError, subprocess.CalledProcessError) as exception:
        typer.echo(f'処理に失敗しました: {exception}', err=True)
        raise typer.Exit(1) from exception
    applied = sum(region.status == 'applied' for region in result.regions)
    typer.echo(
        f'{output_path} に保存しました。参照を減算した区間: {applied}/{len(result.regions)}、出力ピーク: {result.output_peak:.6f}'
    )


if __name__ == '__main__':
    app()

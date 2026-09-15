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
        list[Path] | None,
        typer.Option('--reference', '-r', help='参照音源のファイルまたはフォルダ。複数回指定できます'),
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
        reference (list[Path] | None): 参照ファイルまたは参照フォルダの一覧
        report (Path | None): 任意の処理情報の保存先
        overwrite (bool): 既存出力を置き換えるか
        filter_taps (int): 参照位置の配合を推定する区間長の基準サンプル数
        is_aggressive (bool): 残す声への影響を許容し、参照成分の除去を優先するか
    """

    try:
        # フォルダ内の文書などをデコーダーへ渡さないよう、音声・動画の拡張子で候補を絞る
        media_extensions = {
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
        reference_paths: list[Path] = []
        for path in reference or ():
            # 明示されたファイルは拡張子で制限せず、既存のデコーダーで読み込む
            candidates = [path]
            # サブフォルダへは入らず、指定されたフォルダ直下だけを名前順に集める
            if path.is_dir() is True:
                candidates = []
                for child in sorted(path.iterdir()):
                    # フォルダや音声・動画以外のファイルは収集対象から外す
                    if child.is_file() is False or child.suffix.lower() not in media_extensions:
                        continue
                    # 入力自身や前回の出力を減算へ混ぜないよう、別名のリンクも含めて除外する
                    if any(
                        child.resolve() == excluded.resolve() or (excluded.exists() and child.samefile(excluded))
                        for excluded in (input_path, output_path)
                    ):
                        continue
                    candidates.append(child)
                # フォルダの指定違いで参照なしの処理にならないよう、対象が空ならエラーを返す
                if len(candidates) == 0:
                    raise ValueError(f'参照に使える音声・動画ファイルがフォルダ直下にありません: {path}')
            # ファイルとフォルダを併記しても、同じ参照は1回だけ読み込む
            for candidate in candidates:
                if any(
                    candidate.resolve() == existing.resolve()
                    or (candidate.exists() and existing.exists() and candidate.samefile(existing))
                    for existing in reference_paths
                ):
                    continue
                reference_paths.append(candidate)

        # 処理情報の保存先も先に確認し、音声や参照を JSON で上書きする指定を拒否する
        if report is not None:
            protected_paths = [
                input_path.resolve(),
                output_path.resolve(),
                *(path.resolve() for path in reference_paths),
            ]
            if report.resolve() in protected_paths or (
                report.exists() and any(path.exists() and report.samefile(path) for path in protected_paths)
            ):
                raise ValueError('処理情報の保存先には、入力・出力・参照音声とは別のパスを指定してください。')
            if report.exists() and overwrite is False:
                raise FileExistsError(report)
        with Canceller(reference_paths, filter_taps=filter_taps, is_aggressive=is_aggressive) as canceller:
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

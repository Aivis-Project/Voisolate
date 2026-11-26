# Voisolate

音声からボーカルや話し声をできるだけクリアに取り出す Python ライブラリと CLI です。  
入力を渡すだけで、音源分離 (Big Beta 7) とノイズ除去 (Bleed Suppressor) を組み合わせた既定の処理が動きます。  
BGM や楽曲など「消したい音の元音源」を持っている場合は、参照として指定すると、モデルへ渡す前に一致する成分を減算して除去性能を高められます。

主な用途は、音声合成・音声認識のデータセット作成に向けて、ノイズ・BGM・別の声が重なった素材から声だけを取り出すことです。  
ボーカルだけを抽出して加工する用途と、逆に声を取り除いてインストを作る用途にも使えます。

英語版の説明は [Readme_English.md](Readme_English.md) にあります。

> [!NOTE]  
> Voisolate は Aivis Project の公式サポート対象の製品ではありません。

## インストール

Python 3.13 または 3.14 で動作します。  
音声のデコードには PyAV に同梱された FFmpeg ライブラリを使うため、外部の `ffmpeg` コマンドは不要です。  
ソースから利用する場合は、リポジトリ内で次のコマンドを実行してください。

```bash
uv sync
uv run voisolate -i recording.wav
```

ライブラリとして別の環境へ入れる場合は、wheel を作成してインストールできます。

```bash
uv build --wheel
uv pip install dist/voisolate-1.0.0-py3-none-any.whl
```

モデルによる分離は NVIDIA GPU、Apple Silicon (MPS)、CPU で実行します。  
長い音声には NVIDIA GPU を推奨します。参照音源との対応検索と減算は CPU で処理します。  
参照減算は他の操作へ1コア分を残す並列数を上限とし、工程と音声区間の数に応じて CPU を使います。  
Apple Silicon では注意機構の作業領域を抑えるためにモデルのチャンクを5秒に短くして推論します (出力の差は既定比で約 -40dB)。

`uv sync` では Windows x64 と Linux x64 に CUDA 13.0 版の PyTorch が入ります。  
`pip install` で入れる場合、Linux の PyTorch は CUDA 同梱ですが、Windows は CPU 版が入るので、先に [PyTorch の案内](https://pytorch.org/get-started/locally/) に従って CUDA 版を入れてください。  
PyTorch は 2.8.0 以降に対応し、上限は設けていません (Apple Silicon では audio-separator 0.47 以降が 2.13 以降を要求します)。

分離モデルは初回の利用時に取得し、デフォルトでは `~/.cache/voisolate/` (`XDG_CACHE_HOME` 設定時は `$XDG_CACHE_HOME/voisolate/`) に保存します。  
保存先は環境変数 `VOISOLATE_CACHE_DIR` 、CLI の `--cache-dir` 、または Python API の `cache_dir` 引数で変更できます。  
処理中は音声を一時的な float32 WAV へ保存するため、入力の長さに応じたディスク空き容量が必要です。  
RAM の使用量は入力の長さに比例しないため、2時間を超える音声も 24GB 程度のマシンで処理できます。

## CLI

```bash
# 既定 (ensemble) で声を抽出し、recording.voisolate-ensemble.flac を隣に保存
voisolate -i recording.wav

# 複数のファイルやフォルダをまとめて処理 (フォルダは直下のファイルだけを対象にします)
voisolate -i /audio/session-a -i /audio/session-b

# BGM や楽曲の元音源があれば参照として指定 (ファイルでもフォルダでも、繰り返し指定できます)
voisolate -i voice_recording.wav -r /audio/candidate_bgm

# 処理方式を選ぶ
voisolate -i recording.wav -m separate
voisolate -i recording.wav -m denoise
voisolate -i mixed_voice_and_bgm.wav -m subtract -r clean_voice_only.wav

# 出力先をまとめ、既存の出力を作り直す
voisolate -i /audio/recordings -o /audio/processed -f

# 声とインストの両方を保存する / インストだけを保存する
voisolate -i song.flac --stem both
voisolate -i song.flac --stem inst

# 処理済みの音声へもう一度別の方式を適用する
voisolate -i recording.voisolate-ensemble.flac -m separate --reprocess
```

### 処理方式

`-m / --mode` で選びます。既定は `ensemble` です。

| 方式 | 処理 | 向いている音声 |
| --- | --- | --- |
| `ensemble` (既定) | 音源分離＋ノイズ除去。Big Beta 7 で声を取り出し、Bleed Suppressor の出力と合成して、片方だけでは残る BGM・効果音・かぶりまで取り切る | ほとんどの録音。時間はかかるが最もクリア |
| `separate` | 音源分離のみ。Big Beta 7 だけで声を取り出す | BGM や環境音を落とせれば十分で、速く終えたい録音 |
| `denoise` | ノイズ除去のみ。Bleed Suppressor だけで、声を残したまま雑音やかぶりを抑える | もともと声が明瞭で、少し雑音が乗っているだけの録音 |
| `subtract` | 参照音源に対応する成分の減算だけ (モデルは使わない) | 参照との差分そのものが欲しい場合 |

`ensemble` / `separate` / `denoise` では参照の指定は任意で、指定があれば先に参照成分を減算します。  
`subtract` は参照を必須とし、参照が1件も読み込めない場合は起動時にエラーになります。  
参照を指定したのに入力と一致する箇所が見つからなかった場合は警告を出し、モデルを使う方式ではそのまま抽出を続け、`subtract` ではその入力をスキップします。

### 入力と出力

`-i / --input` にはファイルとフォルダを繰り返し指定できます。  
フォルダは直下の音声・動画ファイル (WAV・FLAC・MP3・M4A・OGG・MKV・MP4 など) だけを対象にし、サブフォルダへは入りません。  
同じ実ファイルを複数の経路で指定しても1回だけ処理します。

出力は 24-bit FLAC で、入力ファイル名に `.voisolate-<方式>` を加えた名前で保存します。  
`-o / --output` を省略すると、それぞれの入力ファイルと同じフォルダへ保存します。

```text
recording.wav
→ recording.voisolate-ensemble.flac          (声)
→ recording.voisolate-ensemble-inst.flac     (インスト。--stem inst または both のとき)
```

`--stem` は保存する音声の種類で、`vocals` (声だけ、既定)、`inst` (入力から声を差し引いた音)、`both` (両方) から選びます。  
`subtract` では声とインストの区別がないため `--stem` は使えず、参照を除いた残りを1本だけ保存します。

モデルを使う方式では、多チャンネル入力も自動でステレオへ変換し、44.1kHz のステレオ音声を出力します。  
入力と同じサンプルレートとチャンネル数へ戻したい場合は `--match-input-format` を指定してください (失われた情報は復元されません)。  
`subtract` は入力のサンプルレートとチャンネル数をそのまま保ちます。

`--keep-intermediate` を指定すると、各工程の音声も隣へ保存します。  
ファイル名の昇順が工程順になるよう番号を付けています。

```text
recording.voisolate-ensemble.1-subtract.flac    (参照減算後。-r を指定して一致があったとき)
recording.voisolate-ensemble.2-separate.flac    (Big Beta 7 の出力)
recording.voisolate-ensemble.3-denoise.flac     (Bleed Suppressor の出力)
recording.voisolate-ensemble.flac               (最終出力)
```

### 処理済み音声のスキップと再処理

入力フォルダに元音声と Voisolate の生成物が混在していても、通常の実行では生成物を処理しません。  
生成物の判定には名前 (`.voisolate-` を含む) と、FLAC 内の専用タグの両方を使うので、ファイル名を変えたり移動したりしても判定できます。  
期待される出力が既に存在する入力も、推論を省いてスキップします。

- `-f / --force` は、元音声から既存の出力を作り直します
- `--reprocess` は、Voisolate の生成物そのものを入力として、もう一度処理を適用します。元の生成物は残し、`recording.voisolate-ensemble.voisolate-separate.flac` のように名前を重ねて保存します

一括処理中に1件が失敗しても残りを続け、終了時に成功・スキップ・失敗の件数をまとめて表示します。  
失敗があった場合の終了コードは 1 です。再実行すると完了済みの入力はスキップされ、失敗分だけを処理します。

処理が途中で止まった場合 (エラー、Ctrl+C、メモリ不足による強制終了など) は、完成済みの工程の音声が出力先の隣の隠しフォルダ `.<入力名>.voisolate-<mode>.work/` に残ります。  
同じコマンドをもう一度実行すると、入力・参照・モードが同じ限り完成済みの工程をそのまま使い、残りの工程だけを処理します。このフォルダは最終出力の保存後に自動で削除されます。

### FLAC に記録するタグ

出力の FLAC には次の4項目だけを記録します。入力のパスやファイル名、処理日時、モデルの内部設定は記録しません。

| キー | 値 |
| --- | --- |
| `VOISOLATE_VERSION` | Voisolate の版 |
| `VOISOLATE_MODE` | 処理方式 |
| `VOISOLATE_STEM` | `vocals` / `inst` (`subtract` の出力は `subtracted`) |
| `VOISOLATE_REFERENCE` | `applied` (参照を実際に減算した) / `none` (参照なし、または一致なし) |

### 参照音源の指定

`-r / --reference` には、入力のどこかで流れている可能性がある、消したい音の元音源を指定します。  
サウンドトラック・BGM・主題歌・挿入歌など、ボーカルなしの曲にもボーカル入りの楽曲にも対応しています。  
尺をそろえる必要はなく、実際には使われていない曲が参照に含まれていても問題ありません。  
入力全体から参照と一致する位置を探し、同じ音源が続く範囲を決め、音量の変化やフェードにも追従して減算します。

参照には、入力で使われたものと同じ録音を指定してください。  
同じ曲でも別の歌唱や演奏では一致せず、その違いが出力へ混入する場合があります。  
残したい声まで同じ録音として参照に含まれる場合、その声も減算されます。

参照減算だけで取り切れる量には上限があり、素材が非可逆圧縮されているほど残りが増えます。  
そのため参照減算は、後段のモデルの負担を減らす前処理として位置付けています。

## Python API

CLI と同じ規則 (出力名・処理済み判定・FLAC 保存・タグ) をライブラリ側が持っているので、アプリケーションから呼んでも同じ結果になります。

1つのファイルを処理する場合は `separate_file()` を使います。  
出力先を省略すると CLI と同じ名前で入力の隣に保存します。

```python
from voisolate import separate_file

result = separate_file('recording.wav', references=['music.wav'])
print(result.output_path, result.sample_rate, result.frames)
```

同じ方式で複数の入力を処理する場合は `Separator` を共有します。  
両方のモデルを保持したまま次の入力へ進み、`with` 文を抜けるとモデルと一時ファイルを解放します。  
`on_progress` に関数を渡すと、工程名と入力名を受け取れます。  
`on_progress_detail` に関数を渡すと、工程ごとの完了数と総数 (`ProgressUpdate`) を受け取れます。CLI の進捗表示もこの通知だけで組み立てています。

ライブラリは標準出力と標準エラーへ直接書きません。  
進捗は上記のコールバックへ、ログは `voisolate` と `audio_separator` のロガーへ流すので、表示するかどうかと出力先は利用側の `logging` 設定で決められます (既定では何も表示しません)。

```python
from voisolate import Separator

with Separator(mode='ensemble', references=['music.wav'], on_progress=print) as separator:
    first = separator.separate_file('first.wav', stem='both')
    second = separator.separate_file('second.wav', output_dir='processed')
```

工程内の進み具合も受け取る場合は、`on_progress_detail` を指定します。  
`ProgressUpdate` の `completed` と `total` は、検索窓・推論チャンク・保存サンプルなどの実処理数です。  
`total` が `None` の処理は総数が未確定で、`status` が `completed` になった時点で完了です。  
`step` がある通知は工程内の詳細を表すため、その完了と工程全体の完了を分けて扱ってください。

```python
from voisolate import ProgressUpdate, Separator


def report(update: ProgressUpdate) -> None:
    print(update.stage, update.step, update.completed, update.total, update.unit, update.status)


with Separator(references=['music.wav'], on_progress_detail=report) as separator:
    result = separator.separate_file('recording.wav')
```

CLI も同じ通知を使い、1ファイルの処理でも工程ごとの割合と処理数を表示します。  
全体はファイルの完了件数で示し、時間は実測の経過時間を表示します。

NumPy 波形には `separate()` を使います。  
配列は float32 とし、モノラルなら1次元、複数チャンネルなら `(サンプル数, チャンネル数)` の2次元で渡してください。  
結果は整数形式へ変換せず、`vocals` と `instrumental` に float32 の波形が入ります。

```python
import soundfile as sf
from voisolate import separate

audio, sample_rate = sf.read('recording.wav', dtype='float32', always_2d=True)
result = separate(audio, sample_rate, mode='denoise', stem='both')
vocals, instrumental = result.vocals, result.instrumental
```

出力名の決定と専用タグの読み取りは、`output_path_for()` と `read_voisolate_tags()` で CLI と同じ規則を使えます。

```python
from voisolate import output_path_for, read_voisolate_tags

path = output_path_for('recording.wav', mode='ensemble', stem='inst')
tags = read_voisolate_tags('recording.voisolate-ensemble.flac')
```

### 参照による減算だけを使う場合

`cancel_file()` 、`cancel()` 、`Canceller` は、参照と対応する成分だけを減算します。  
入力のサンプルレート、サンプル数、チャンネル数を保ち、モデルの取得とロードも省略します。

```python
from voisolate import cancel_file

result = cancel_file('input.wav', 'output.wav', references=['music.wav'])
```

同じ内容のステレオ版・5.1ch 版のように、開始時刻がそろった複数の音声を1つの参照として束ねる場合は `ReferenceTracks` を使います。  
参照音の除去を優先して残す声への影響を許容する強力モードは `is_aggressive=True` で指定できますが、声質が変わる場合があるため通常は既定のままにしてください。

```python
from voisolate import Canceller, ReferenceTracks

references = [ReferenceTracks(['main-stereo.wav', 'main-surround.wav'])]
with Canceller(references) as canceller:
    result = canceller.cancel_file('voice_recording.wav', 'voice.wav')
```

## 開発

```bash
uv sync
uv run task lint    # リンターと型検査 (自動修正あり)
uv run task format  # フォーマッター
uv run task test    # テスト
uv run voisolate --help
```

データの生成と評価に使うコードは `evaluation/` に置き、配布パッケージから分離しています。

## ライセンス

[MIT License](License.txt)

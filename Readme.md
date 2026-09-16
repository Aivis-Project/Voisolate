# Voisolate

音声からボーカルや話し声を抽出する Python ライブラリと CLI です。  
Big Beta 7 で音源を分離し、Bleed Suppressor で残った雑音を除去します。  
混ざっている BGM や楽曲の元音源を持っている場合は、参照として指定すると、モデルへ渡す前に一致する成分を減算できます。

## インストール

Python 3.13 または 3.14 と、PATH にある FFmpeg を使用します。  
ソースから利用する場合は、リポジトリ内で次のコマンドを実行してください。

```bash
uv sync
uv run voisolate input.wav output.wav
```

ライブラリとして別の環境へ入れる場合は、wheel を作成してインストールできます。

```bash
uv build --wheel
uv pip install dist/voisolate-0.1.0-py3-none-any.whl
```

モデルによる分離は NVIDIA GPU または CPU で実行します。  
長い音声には NVIDIA GPU を推奨します。参照音源との対応検索と減算は CPU で処理します。  

`uv sync` では Windows x64 と Linux x64 に CUDA 13.0 版の PyTorch が入ります。  
wheel のインストール先では、その環境で使用する PyTorch を用意してください。

分離モデルは初回の利用時に取得し、ホームディレクトリの `.cache/audio-separator/` に保存します。  
PyTorch と音源分離用の依存は通常のインストールに含まれます。  
処理中は音声を一時的な float32 WAV へ保存するため、入力の長さに応じたディスク空き容量が必要です。

## CLI

```bash
# 既定は音源分離とノイズ除去の2段処理
voisolate input.wav output.wav

# BGM の元音源がある場合は参照として追加
voisolate input.wav output.wav --reference music.wav --report result.json

# 音源分離だけ、またはノイズ除去だけを選ぶ場合
voisolate input.wav output.wav --mode separate
voisolate input.wav output.wav --mode denoise

# 複数の楽曲や別版も、ファイルごとに参照へ追加できます
voisolate input.m4a output.wav -r track-a.wav -r track-b.wav -r track-a-another-version.wav

# フォルダ直下の音声・動画をまとめて参照へ追加できます
voisolate input.wav output.wav -r ./references

# 残す声への影響を許容し、参照音の除去を優先する場合
voisolate input.wav output-aggressive.wav -r music.wav --aggressive
```

| 方式 | 処理 | 向いている音声 |
| --- | --- | --- |
| `separate-and-denoise` (既定) | Big Beta 7 → Bleed Suppressor | BGM に加え、かぶりや雑音も多い録音 |
| `separate` | Big Beta 7 | BGM を含む音声 |
| `denoise` | Bleed Suppressor | 声が明瞭で、雑音だけが気になる録音 |

`--report` で保存する JSON には、処理方式と音声形式、使用したモデル名が入ります。  
参照を指定した場合は、対応する参照と時刻、減算を適用または見送った理由も記録します。  
既存の出力を置き換える場合は `--overwrite` を指定してください。  
入力や参照と同じファイルへの出力はエラーになります。

出力は 44.1kHz のステレオの float32 WAV で、再生時間は入力に合わせます。  
入力と同じサンプルレートとチャンネル数が必要な場合は、`--match-input-format` を指定してください。  
この変換で、分離やチャンネルの混合によって失われた情報が復元されるわけではありません。

通常は最終音声だけを保存します。  
`--intermediate-dir ./intermediates` を指定すると、参照を使った場合の `reference-cancelled.wav` と、2段処理の場合の `separated.wav` も残せます。

### 参照音源の指定

`-r` にはファイルとフォルダを混在させて指定できます。  
フォルダでは WAV・FLAC・MP3・M4A・OGG・MKV・MP4 などの音声・動画をファイル名順に読み込み、サブフォルダは対象外とします。  
処理対象と出力先のファイルはフォルダからの収集時に除外し、重複する参照は1回だけ読み込みます。  
対象になるファイルがないフォルダや、読み込めない参照があればエラーになります。

同じ内容のステレオ版と 5.1ch 版など、時刻がそろった複数の音声を同時に使う場合は、`--reference-track` を繰り返して指定します。  
それぞれのチャンネルをまとめて1つの参照として処理するため、事前に多チャンネル WAV を作る必要がありません。  
開始時刻はそろえ、長さが異なる場合は全トラックに共通する範囲を使います。

```bash
voisolate recording.wav voice.wav --reference-track bgm-stereo.wav --reference-track bgm-surround.wav
```

`--aggressive` は、帯域ごとの短い音量変化や音色差にも追従する強力モードです。  
参照音の除去を優先するため、重なった発話の一部や息、声質も変わる場合があります。  
通常モードの出力と聴き比べて選んでください。

参照には、入力で使われたものと同じ録音を指定してください。  
残したい声まで同じ録音として参照に含まれる場合、その声も減算されます。  
歌を残して伴奏を減らす用途では、歌声を含まない参照を用意してください。  
入力と伴奏だけが一致し、参照側に別の歌声が含まれる場合は、その歌声が逆相で出力へ混入することがあります。

入力全体から参照と一致する位置を探し、前後の対応をまとめて、同じ音源が続く範囲を決めます。  
その範囲では音量の変化や短いタイミングの調整に追従し、フェードの途中も連続して減算します。  
位置の検索には3秒と5秒の区間を使います。  
短いジングルなど、対応する参照の長さが検索窓に足りない場面は見送ることがあります。

## Python API

1つのファイルを処理する場合は、`separate_file()` を使えます。  
CLI と同じく、参照を省略してもモデルで声を抽出します。

```python
from voisolate import separate_file

result = separate_file('input.wav', 'output.wav', references=['music.wav'])
print(result.sample_rate, result.frames, result.output_peak)
```

同じ方式で複数の入力を処理する場合は、`Separator` を共有できます。  
単一モデルの方式ではロード済みモデルを再利用し、2段処理では使用する順にモデルを入れ替えます。  
参照の検索用データも再利用し、`with` 文を抜けるとモデルと一時ファイルを解放します。

```python
from voisolate import ReferenceTracks, Separator

references = [ReferenceTracks(['main-stereo.wav', 'main-surround.wav'])]
with Separator(mode='separate', references=references) as separator:
    first = separator.separate_file('first.wav', 'first-output.wav')
    second = separator.separate_file('second.wav', 'second-output.wav')
```

NumPy 波形には `separate()` を使います。  
配列は float32 とし、モノラルなら1次元、複数チャンネルなら `(サンプル数, チャンネル数)` の2次元で渡してください。  
入力配列はそのまま保持され、結果の `audio` に抽出した波形が入ります。

```python
import soundfile as sf
from voisolate import separate

audio, sample_rate = sf.read('input.wav', dtype='float32', always_2d=True)
result = separate(audio, sample_rate, mode='denoise', should_match_input_format=True)
output_audio = result.audio
```

`mode` は CLI と同じ3方式を受け付けます。  
入力形式への変換は `should_match_input_format=True` 、中間音声の保存先は `separate_file()` の `intermediate_dir` で指定します。  
`result.metadata()` は、波形を含めずに JSON へ保存できる情報を返します。

### 参照による減算だけを使う場合

`cancel_file()` 、`cancel()` 、`Canceller` は、参照と対応する成分だけを減算します。  
入力のサンプルレート、サンプル数、チャンネル数を保ち、モデルの取得とロードも省略します。

```python
from voisolate import cancel_file

result = cancel_file('input.wav', 'output.wav', references=['music.wav'])
```

同じ参照で複数の入力を処理する場合は `Canceller` を共有でき、NumPy 波形には `cancel()` を使えます。  
強力モードは `is_aggressive=True` で指定します。  
参照減算の結果にある `estimated_reference_energy_ratio` は、入力に対する推定参照成分のエネルギー比です。  
区間を選別するための推定値として利用でき、主声の有無は別に判定する必要があります。

## 音声の保存と後段の処理

参照による減算だけを使う場合、float32 WAV は、1.0 を超えるピークも保ったまま保存します。  
整数 PCM へ変換する場合は、保存先に合わせて音量を調整してください。  
モデルによる分離では、入力のピークが 0.9 を超える場合に音量を下げてから処理します。  
モノラル出力が必要な場合も分離まではステレオを保ち、最後にチャンネルを変換します。

データの生成と評価に使うコードは `evaluation/` に置き、配布パッケージから分離しています。

## 映像からの対応確認

同じ画角の映像を抜粋した入力では、代表フレームを比較して参照内の位置を調べられます。  
次の例では FFmpeg で画像と表示時刻を取り出し、連続する複数フレームの一致を JSON に保存します。  
画像が混ざるワイプや単調な静止画には未対応の観測も残るため、結果に含まれる範囲は、最初と最後に対応を確認できた時刻として扱ってください。

```bash
ffmpeg -skip_frame nokey -i reference.mkv -map 0:v:0 -an -sn -vf scale=64:36:flags=area,showinfo -fps_mode passthrough -pix_fmt gray -f rawvideo reference.gray 2> reference.log
ffmpeg -skip_frame nokey -i input.mkv -map 0:v:0 -an -sn -vf scale=64:36:flags=area,showinfo -fps_mode passthrough -pix_fmt gray -f rawvideo input.gray 2> input.log
uv run python -m evaluation.video --reference-prefix reference --input-prefix input --output correspondence.json
```

これは音声の位置合わせを検証するための補助処理です。  
映像の対応を音声へ使う際は、その近くで波形を精密に合わせ、映像と音声の切り替わりが一致するかも確認する必要があります。

## Development

```bash
# 依存関係をインストール
uv venv
uv sync

# リント・フォーマット・テスト
uv run task lint    # リンター&型チェック実行（自動修正）
uv run task format  # フォーマッター実行
uv run task test    # テスト実行

# CLI コマンド実行
uv run voisolate --help
```

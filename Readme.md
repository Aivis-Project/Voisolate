# Voisolate

参照音源と対応する成分を探し、入力音声から減算する Python ライブラリです。  
BGM や楽曲の参照音源を使って、そこへ重なった発話を取り出す前処理として利用できます。  
入力のサンプルレート、サンプル数、チャンネル数を保ち、結果は float32 WAV として保存します。

## インストール

Python 3.13 または 3.14 を使用します。  
ソースから wheel を作成してインストールする場合は、次のコマンドを実行してください。

```bash
uv sync
uv build --wheel
uv pip install dist/voisolate-0.1.0-py3-none-any.whl
```

M4A など libsndfile で直接開けない形式の読み込みには、PATH にある FFmpeg を使用します。  
この場合は音声全体を一時的な float32 WAV へデコードするため、その長さに応じたディスク空き容量が必要です。  
減算処理は CPU で実行し、Voisolate 本体の推論用モデルのダウンロードは不要です。

## CLI

```bash
voisolate input.wav output.wav --reference music.wav --report result.json

# 複数の楽曲や別版も、ファイルごとに参照へ追加できます
voisolate input.m4a output.wav -r track-a.wav -r track-b.wav -r track-a-another-version.wav

# フォルダ直下の音声・動画をまとめて参照へ追加できます
voisolate input.wav output.wav -r ./references

# 残す声への影響を許容し、参照音の除去を優先する場合
voisolate input.wav output-aggressive.wav -r music.wav --aggressive
```

参照が確認できた区間だけを減算し、結果の JSON に対応する参照と時刻、適用または見送りの理由を保存します。  
既存の出力を置き換える場合は `--overwrite` を指定してください。  
入力や参照と同じファイルへの出力はエラーになります。

`-r` にはファイルとフォルダを混在させて指定できます。  
フォルダでは WAV・FLAC・MP3・M4A・OGG・MKV・MP4 などの音声・動画をファイル名順に読み込み、サブフォルダは対象外とします。  
処理対象と出力先のファイルはフォルダからの収集時に除外し、重複する参照は1回だけ読み込みます。  
対象になるファイルがないフォルダや、読み込めない参照があればエラーになります。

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

1つのファイルを処理する場合は、`cancel_file()` を使えます。

```python
from voisolate import cancel_file

result = cancel_file('input.wav', 'output.wav', references=['music.wav'])
print(result.sample_rate, result.frames, result.output_peak)
```

強力モードは `cancel_file()` 、`cancel()` 、`Canceller()` の `is_aggressive=True` で指定できます。  
動作モードは処理結果と `metadata()` の `is_aggressive` に記録されます。

同じ参照で複数の入力を処理する場合は、`Canceller` を共有すると検索用の特徴を再利用できます。  
`with` 文を抜けると、参照ファイルと一時デコードを解放します。

```python
from voisolate import Canceller

with Canceller(['music-a.wav', 'music-b.wav']) as canceller:
    first = canceller.cancel_file('first.wav', 'first-output.wav')
    second = canceller.cancel_file('second.wav', 'second-output.wav')
```

NumPy 波形には `cancel()` を使います。  
配列は float32 とし、モノラルなら1次元、複数チャンネルなら `(サンプル数, チャンネル数)` の2次元で渡してください。  
入力配列はそのまま保持され、結果の `audio` に同じ形状の出力が入ります。

```python
import soundfile as sf
from voisolate import cancel

audio, sample_rate = sf.read('input.wav', dtype='float32', always_2d=True)
result = cancel(audio, sample_rate, references=['music.wav'])
output_audio = result.audio
```

`result.metadata()` は、波形を含めずに JSON へ保存できる情報を返します。  
`estimated_reference_energy_ratio` は、入力に対する推定参照成分のエネルギー比です。  
区間を選別するための推定値として利用でき、主声の有無は別に判定する必要があります。

## 音声の保存と後段の処理

float32 WAV は、1.0を超えるピークも保ったまま保存します。  
整数 PCM へ変換する場合は、保存先に合わせて音量を調整してください。  
Big Beta 7 と組み合わせる場合は、ステレオのまま分離器へ渡し、必要なモノラル化を最後に行います。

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

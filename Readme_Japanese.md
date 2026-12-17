<!-- omit in toc -->
# Voisolate

**逆位相の参照減算と Mel-Band Roformer によるクリアな声の抽出。**

[![PyPI](https://img.shields.io/pypi/v/voisolate?color=blue)](https://pypi.org/project/voisolate/)
[![Python](https://img.shields.io/pypi/pyversions/voisolate)](https://pypi.org/project/voisolate/)
[![ci](https://github.com/Aivis-Project/Voisolate/actions/workflows/ci.yml/badge.svg)](https://github.com/Aivis-Project/Voisolate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Aivis-Project/Voisolate/blob/refs/heads/master/License.txt)

<img src="https://raw.githubusercontent.com/Aivis-Project/Voisolate/refs/heads/master/assets/overview-ja.png" alt="Voisolate の2段ハイブリッド構成: TTS / ASR データセット前処理パイプラインと高品質ボーカル・インスト分離" width="840"><br>

> [!TIP]  
> **🌐 English version is available: [Readme.md](https://github.com/Aivis-Project/Voisolate/blob/refs/heads/master/Readme.md)**

**BGM や楽曲などの背景ノイズを含むボイスデータから学習用のクリアな声を抽出する TTS / ASR データセット前処理パイプラインを主用途としつつ、単体で既存楽曲のボーカル抽出・ボーカル除去（インスト作成）にも利用できる Python ライブラリ・CLI です。**

- **主な用途: TTS / ASR データセット前処理**
  - 背後に BGM や楽曲が流れているボイスデータに対し、該当しそうな BGM・楽曲の音源をフォルダに入れて `-r / --reference` で参照させるだけで処理できます。  
    未使用の曲がフォルダに含まれていても、自動で照合して必要な区間だけを処理します。
  - 一致した BGM・楽曲は逆位相で事前に大きく打ち消し、残った圧縮ノイズや未参照区間の背景音楽・効果音（SE）を **Mel-Band Roformer** の並列アンサンブルで除去します。  
    分離処理で低下した音量も元のスケールへ自動補正します。
- **応用用途: ボーカル抽出・インスト作成・BGM 抽出**
  - 参照音源を使わない場合でも、Mel-Band Roformer の単体フロントエンドとして既存楽曲からのボーカル抽出やボーカル除去（インスト作成、`--stem inst` / `--stem both`）に利用できます。
  - 声のみの音源と「その声＋BGM の混合データ」がある場合は、声のみの音源を `-r` に指定して `-m subtract` を実行することで、声を打ち消して BGM だけを抽出することもできます。

> [!NOTE]  
> Voisolate は Aivis Project の公式サポート対象ではありません。

- [なぜ Voisolate なのか](#なぜ-voisolate-なのか)
- [主な用途と応用](#主な用途と応用)
  - [1. TTS / ASR データセット前処理パイプライン（メイン用途）](#1-tts--asr-データセット前処理パイプラインメイン用途)
  - [2. 既存楽曲からのボーカル抽出・ボーカル除去（インスト作成）](#2-既存楽曲からのボーカル抽出ボーカル除去インスト作成)
  - [3. 声のみの音源を参照した混合データからの BGM 抽出](#3-声のみの音源を参照した混合データからの-bgm-抽出)
- [仕組み](#仕組み)
  - [第1段: 全自動リファレンスマッチングと逆位相減算](#第1段-全自動リファレンスマッチングと逆位相減算)
  - [第2段: Mel-Band Roformer 並列アンサンブル・自動音量復元・長尺ストリーミング](#第2段-mel-band-roformer-並列アンサンブル自動音量復元長尺ストリーミング)
- [インストール](#インストール)
  - [PyPI からインストールする場合](#pypi-からインストールする場合)
  - [リポジトリから実行する場合](#リポジトリから実行する場合)
- [CLI の使い方](#cli-の使い方)
  - [処理モード (`-m / --mode`)](#処理モード--m----mode)
  - [入出力と保存形式](#入出力と保存形式)
    - [対応メディア形式](#対応メディア形式)
    - [24-bit FLAC 出力](#24-bit-flac-出力)
    - [サンプルレートとチャンネル数](#サンプルレートとチャンネル数)
    - [出力ファイル名の規則](#出力ファイル名の規則)
- [参照音源の選び方](#参照音源の選び方)
- [Python API](#python-api)
  - [単一ファイルの前処理・抽出 (`separate_file`)](#単一ファイルの前処理抽出-separate_file)
  - [モデルと参照特徴量を保持したデータセット一括処理・ステム分離 (`Separator`)](#モデルと参照特徴量を保持したデータセット一括処理ステム分離-separator)
  - [NumPy 配列のインメモリ処理 (`separate`)](#numpy-配列のインメモリ処理-separate)
  - [参照音源の波形減算だけを行う場合 (`Canceller`・`ReferenceTracks`)](#参照音源の波形減算だけを行う場合-cancellerreferencetracks)
  - [出力パスの解決と専用タグの読み取り](#出力パスの解決と専用タグの読み取り)
- [開発](#開発)
- [ライセンス](#ライセンス)

## なぜ Voisolate なのか

**音声合成（TTS）や音声認識（ASR）のデータセット作成において、大音量の BGM や歌入り楽曲・効果音が重なったボイスデータを単一の音源分離モデルだけで処理しようとすると、学習品質を損なう問題に直面します。**

従来の分離モデル単体に背景の伴奏・歌声・効果音の除去をすべて担わせると、次の2つの問題が発生します。

1. **高域のシャリシャリ感と声痩せ**
   - 大音量の背景音を除去するために強い分離マスクがかかると、声の自然な倍音まで一緒に削り取られます。  
     その結果、高域がシャリシャリした金属的な質感（アーティファクト）や位相の乱れが生じ、音声合成モデルの学習データにおいて致命的な音質劣化につながります。
2. **ボーカル入り楽曲が重なったときの歌声残留**
   - ボイスの背後でボーカル入りの主題歌や挿入歌などの楽曲が流れている場面では、分離モデル単体では背景の歌声も「ボーカル」と判定してしまいます。  
     そのため、除去したいはずの歌声が学習データ側に残ります。

**Voisolate は、パラメータ調整不要の「逆位相での事前減算 ＋ 並列 Mel-Band Roformer」の2段構えで、これら2つの問題を解決します。**

- **第1段: 候補フォルダからの全自動マッチング＆逆位相減算**
  - 背後に流れていそうな BGM や楽曲（ボーカルなし・ボーカルありの両方）をフォルダに入れて `-r` で参照させるだけで処理できます。  
    使われていない曲を事前に仕分けたり、再生位置を手動で揃えたりする必要はありません。
  - 一致した楽曲と区間をサブサンプル精度で自動判定し、音量ダッキングやフェードに追従しながら波形領域で逆位相減算します。  
    声の位相と芯を損なわずに、背景音楽だけを事前に大きく打ち消すことができます。
- **第2段: 自動音量補正＆Mel-Band Roformer 2モデルの並列 `min_fft` アンサンブル**
  - 第1段で一致した楽曲を大きく打ち消した後、残った圧縮音源（AAC・MP3・Ogg Vorbis 等）由来の微細な残差を、後段の2モデル並列アンサンブルで除去します。  
    対応する参照 BGM がない区間の背景音楽や効果音（SE）も、この段階でまとめて取り除きます。
  - アンサンブルでは、BGM・伴奏・SE 分離に強い **Big Beta 7** と、残留ノイズ・音漏れ抑制に強い **Bleed Suppressor** を並列に適用し、周波数ビン最小値選択（`min_fft`）で統合します。  
    分離バックエンド内部のピーク正規化で低下した音量も自動で元のスケールへ補正・復元するため、データセット全体で声の音量バランスが崩れません。

## 主な用途と応用

### 1. TTS / ASR データセット前処理パイプライン（メイン用途）

背後に BGM・歌入り楽曲・効果音などのノイズを含むボイスデータから、学習用のクリアな発話データを一括抽出します。  
既知の BGM・楽曲フォルダを参照した逆位相減算（`-r`）と Mel-Band Roformer 並列アンサンブルの2段構えにより、高域のシャリシャリ感を抑えた自然な音質を保てます。

### 2. 既存楽曲からのボーカル抽出・ボーカル除去（インスト作成）

参照音源を指定しなくても、Mel-Band Roformer 2モデル並列 `min_fft` アンサンブルの単体フロントエンドとして動作します。  
既存楽曲からのクリアなボーカル抽出（既定の `--stem vocals`）はもちろん、ボーカルを除去してインストを作成する用途（`--stem inst`）や両方を同時に保存する用途（`--stem both`）にもワンコマンドで利用できます。

### 3. 声のみの音源を参照した混合データからの BGM 抽出

ボーカルやボイスのみが含まれた音源と、BGM 合成後の混合データの両方が手元にある場合の応用です。  
声のみの音源を `-r` に指定して `-m subtract` を実行すると、混合データから声だけを逆位相で減算し、元のサンプルレートとチャンネル数を保ったまま BGM だけを抽出できます。

## 仕組み

### 第1段: 全自動リファレンスマッチングと逆位相減算

<img src="https://raw.githubusercontent.com/Aivis-Project/Voisolate/refs/heads/master/assets/reference-subtraction-ja.png" alt="第1段: 候補 BGM・楽曲フォルダの高速検索、一致区間の逆位相減算、未参照区間・効果音の第2段への引き渡し" width="840"><br>

1. **軽量な特徴量による高速候補検索**
   - `--reference` に渡された全ファイルから 20Hz のコンパクトな帯域特徴量を抽出して照合します。  
     数十曲入りのサウンドトラックや BGM フォルダを丸ごと渡しても、生波形を RAM に保持せずに高速走査できます。
2. **サブサンプル波形アライメント**
   - 候補区間を実波形の相関で検証し、1サンプル未満の位相ずれ・わずかな再生クロック差・途中のカット編集・ループ再生の境界まで精密に追跡します。
3. **音量フェードに追従し主音声を守る線形フィルタ**
   - 短いインパルス応答の線形適応フィルタが台詞裏の音量ダッキングやフェード、ミックス差を吸収しつつ、参照音源と無相関な主音声の振幅と位相を保護します。  
     参照フォルダにない BGM の区間や効果音（SE）は、波形を劣化させずにそのまま第2段へ引き渡します。

### 第2段: Mel-Band Roformer 並列アンサンブル・自動音量復元・長尺ストリーミング

<img src="https://raw.githubusercontent.com/Aivis-Project/Voisolate/refs/heads/master/assets/roformer-ensemble-ja.png" alt="第2段: Big Beta 7 と Bleed Suppressor の並列 min_fft 合成、自動音量スケール復元、長尺ストリーミングとステム出力" width="840"><br>

- **並列 `min_fft` 合成による声質劣化の回避**
  - 同じ入力波形を **Big Beta 7** と **Bleed Suppressor** の両方へ並列に渡し、短時間フーリエ変換（STFT）の各時間・周波数ビンで小さい振幅を採用する `min_fft` で統合します。  
    両モデルが共通して残した声の倍音は保持したまま、未参照区間の BGM・効果音・逆位相減算後の圧縮ノイズを一括で除去します。
- **分離に伴う音量低下の自動補正・スケール復元**
  - 一般的な分離バックエンドは入力ピークが `0.9` を超えると内部で出力を減衰させますが、Voisolate は工程ごとのスケーリング係数を管理して元の振幅スケールへ自動で戻します。  
    抽出後の声の音量が意図せず低下することなく、元音声との差分で作成するインスト出力（`--stem inst`）も正確な音量バランスで算出されます。
- **2時間超の長尺音声も 24GB RAM で処理**
  - モデルのチャンク境界に揃えた20分ウィンドウでの分割推論と、ブロック単位で読み書きするストリーミング `min_fft` 合成・FLAC 保存を採用しています。  
    これにより、RAM 使用量が入力音声の長さに比例して増えません。
- **中断からの自動レジューム**
  - 各工程の完了済み音声（float32 WAV）は出力先と同じフォルダ内の隠し作業フォルダに保持され、最終 FLAC の書き出し完了後に自動削除されます。  
    バッチ処理の途中で `Ctrl+C` やメモリ不足で停止しても、同じコマンドを再実行すれば完了済みの工程を再利用して途中から再開できます。

## インストール

**Python 3.13 以降に対応しています。**  
音声や動画コンテナのデコードには PyAV に同梱された FFmpeg ライブラリを使用するため、OS に別途 `ffmpeg` コマンドをインストールする必要はありません。

### PyPI からインストールする場合

```bash
pip install -U voisolate
```

[uv](https://docs.astral.sh/uv/) を使う場合は次のコマンドで導入できます。

```bash
uv add voisolate
```

独立した CLI ツールとして導入する場合は `uv tool install` を使用します。

```bash
uv tool install voisolate
```

### リポジトリから実行する場合

```bash
git clone https://github.com/Aivis-Project/Voisolate.git
cd Voisolate
uv sync
uv run voisolate -i voice_data.wav -r ./candidate_bgm/
```

> [!IMPORTANT]  
> **Windows で `pip install` を使う場合の CUDA 版 PyTorch 導入について**  
> リポジトリ内で `uv sync` を実行する場合は、Windows x64・Linux x64 ともに CUDA 13.0 版の PyTorch が自動でインストールされます。  
> 一方、`pip install voisolate` で導入する場合、Linux 版の PyTorch は標準で CUDA 同梱ですが、Windows 版の PyPI 標準 wheel は CPU 専用です。  
> NVIDIA GPU を搭載した Windows 環境で `pip` を使う場合は、先に [PyTorch 公式の手順](https://pytorch.org/get-started/locally/) に従って CUDA 対応版の PyTorch をインストールしてください。

> [!NOTE]  
> **対応デバイスと初回実行時のモデルキャッシュ**  
> - 分離モデルの推論は **NVIDIA GPU (CUDA)**・**Apple Silicon (MPS)**・**CPU** に対応しています（データセットの一括前処理や長尺音声には NVIDIA GPU を推奨します）。  
>   参照音源の検索と逆位相減算は常にマルチコア CPU で並列実行されます。
> - PyTorch は 2.8.0 以降に対応しています（Apple Silicon では `audio-separator` 0.47 以降が PyTorch 2.13 以降を必要とします）。
> - 分離モデルの重みは初回実行時に自動で取得され、標準では `~/.cache/voisolate/`（`XDG_CACHE_HOME` 設定時は `$XDG_CACHE_HOME/voisolate/`）に保存されます。  
>   保存先は環境変数 `VOISOLATE_CACHE_DIR`・CLI の `--cache-dir`・Python API の `cache_dir` 引数で変更できます。
> - 処理中は一時的な float32 WAV を出力先と同じフォルダへ書き出すため、入力音声の長さに応じたディスクの空き容量を確保してください。

## CLI の使い方

**データセット用のボイスフォルダ（と任意の候補 BGM フォルダ）または既存楽曲を渡すだけで、用途に応じた最適な既定設定でそのまま動作します。**

```bash
# 【メイン用途】候補の BGM・楽曲フォルダを参照して逆位相減算＋Roformer による除去を行い、TTS/ASR 用のクリーンな声を一括抽出する
voisolate -i ./raw_voice_dataset/ -r ./candidate_bgm_and_songs/ -o ./clean_voice_dataset/

# 参照音源なしで単体の音声・楽曲からボーカル・話し声を抽出する (voice_01.voisolate-ensemble.flac を同じフォルダに保存)
voisolate -i voice_01.wav

# 【応用】既存楽曲からボーカルを除去してインストを作成する (--stem inst) / ボーカルとインストの両方を保存する (--stem both)
voisolate -i song.flac --stem inst
voisolate -i song.flac --stem both
```

用途に応じたオプション指定の例です（必要な場合だけ指定してください）。

```bash
# 複数の収録フォルダを一括で前処理する (フォルダは直下のファイルが対象)
voisolate -i ./session_a/ -i ./session_b/ -r ./bgm_candidates/

# Big Beta 7 単体で高速に BGM・伴奏を分離する
voisolate -i recording.wav -m separate

# Bleed Suppressor 単体で音漏れや軽い残留ノイズだけを抑える
voisolate -i clean_speech.wav -m denoise

# 【応用】声のみの音源を参照に指定して混合データから声だけを逆位相減算し、BGM 側だけを抽出する (元のサンプルレートとチャンネル数を保持)
voisolate -i mixed_voice_and_bgm.wav -m subtract -r clean_voice_only.wav

# 既存の出力があっても元音声から再生成し (-f)、各段階の中間音声 (.1-subtract, .2-separate, .3-denoise) も保存する
voisolate -i voice_01.wav -r ./bgm_candidates/ -f --keep-intermediate

# Voisolate が生成した音声ファイルに対して、さらに別のモードを重ねて適用する
voisolate -i voice_01.voisolate-ensemble.flac -m separate --reprocess
```

### 処理モード (`-m / --mode`)

| モード | 処理内容 | 向いている用途 |
| --- | --- | --- |
| `ensemble` (既定) | 参照指定時は先に逆位相減算し、**Big Beta 7** と **Bleed Suppressor** を並列推論して `min_fft` で統合（音源分離＋ノイズ除去） | TTS / ASR 学習データの前処理や、既存楽曲からの高品質なボーカル抽出・インスト作成 |
| `separate` | 参照指定時は先に逆位相減算し、**Big Beta 7** による音源分離だけを実行 | BGM や伴奏を除去できれば十分で、処理速度を優先したい場合 |
| `denoise` | 参照指定時は先に逆位相減算し、**Bleed Suppressor** によるノイズ・音漏れ抑制だけを実行 | もともと声が明瞭で、わずかな残留ノイズや音漏れだけを抑えたい場合 |
| `subtract` | 参照音源と一致する成分の線形減算だけを実行（分離モデルの取得・推論は行わない） | 元のサンプルレートとチャンネル数を保ったまま純粋な波形差分を得たい場合（声のみの音源を減算して BGM を抽出する応用など） |

`ensemble`・`separate`・`denoise` では `--reference` の指定は任意ですが、`subtract` では1件以上の参照音源が必須です。  
`--reference` を指定したものの入力内に一致する箇所が見つからなかった場合は警告を表示し、モデルを使用するモードではそのままモデルによる抽出を続行します（`subtract` では同一波形のコピーを作らないようその入力をスキップします）。

### 入出力と保存形式

#### 対応メディア形式

`-i / --input` と `-r / --reference` には、ファイルとフォルダを繰り返し指定できます。  
フォルダを指定した場合は直下の音声・動画ファイル（`wav`・`flac`・`mp3`・`m4a`・`aac`・`ogg`・`opus`・`mp4`・`mkv`・`webm`・`mov`・`ts`・`m2ts` など）を一括で処理対象とし、サブフォルダ内は探索しません。

#### 24-bit FLAC 出力

処理途中の中間データはすべて `float32` で扱い、最終保存時にのみ 24-bit FLAC へ変換します。  
ピークが `1.0` を超える場合だけクリッピングを防ぐため全体の音量を一律に下げ、超えない場合は元の音量スケールをそのまま維持します。

#### サンプルレートとチャンネル数

モデルを使用するモードでは 5.1ch などの多チャンネル入力も自動でステレオへ変換し、**44.1kHz ステレオ**で出力します。  
入力と同じサンプルレート・チャンネル数へ戻して保存したい場合は `--match-input-format` を指定してください（処理で失われた帯域やサラウンド配置は復元されません）。  
なお、`subtract` は常に入力のサンプルレート・サンプル数・チャンネル数をそのまま保ちます。

#### 出力ファイル名の規則

出力ファイルは入力ファイル名にモード名や工程番号を付与して命名します。

```text
voice_01.wav
├── voice_01.voisolate-ensemble.flac               (抽出した声・ボーカル / 既定)
├── voice_01.voisolate-ensemble-inst.flac          (ボーカル除去後のインスト / --stem inst または both 指定時)
├── voice_01.voisolate-ensemble.1-subtract.flac    (--keep-intermediate / 参照逆位相減算後)
├── voice_01.voisolate-ensemble.2-separate.flac    (--keep-intermediate / Big Beta 7 の出力)
└── voice_01.voisolate-ensemble.3-denoise.flac     (--keep-intermediate / Bleed Suppressor の出力)
```

> [!TIP]  
> **処理済みファイルの自動スキップと専用 FLAC タグ**  
> 入力フォルダの中に元音声と Voisolate の出力ファイルが混在していても、通常の実行では出力ファイルを自動でスキップします。  
> ファイル名（`.voisolate-` を含むか）だけでなく FLAC 内の専用タグ（`VOISOLATE_VERSION`・`VOISOLATE_MODE`・`VOISOLATE_STEM`・`VOISOLATE_REFERENCE`）でも判定するため、出力ファイルをリネーム・移動した後でも誤って二重処理されることはありません。

## 参照音源の選び方

**入力から事前に減算したい音の「元音源」を `-r / --reference` に渡してください。**

該当しそうな BGM やサウンドトラックのフォルダを、使われていない曲が含まれたまま丸ごと指定しても問題ありません。  
使われていない曲は自動で無視され、一致する参照音源がなかった区間の BGM や効果音は第2段の Mel-Band Roformer がそのまま除去します。

参照音源はインストの劇伴・BGM だけでなく、ボーカル入りの主題歌や挿入歌にも対応しています。  
入力音声と長さが異なっていても、途中の1フレーズだけ使われていても、フェードイン・フェードアウトしていても自動で追従するため、事前の頭出しや尺合わせは不要です。

また、ボーカルやボイスのみの音源と BGM 合成済みデータがある場合は、声のみの音源を `-r` に渡し `-m subtract` を指定することで、声を打ち消して BGM だけを残せます。

> [!WARNING]  
> **必ず入力にミックスされたものと同じ録音を使い、残したい音そのものを `--reference` に含めないでください。**  
> - 同じ楽曲でも別テイク・ライブ音源・カバー演奏などは波形が一致しないため減算できず、差分が混入する原因になります。  
> - 逆位相減算は `--reference` と一致する波形を減算します。  
>   声を残したいときは残したい話者の声が参照ファイルに含まれていないこと、逆に `-m subtract` で BGM を残したいときは声のみの音源だけを参照に指定していることを必ず確認してください。

## Python API

**出力ファイル名・処理済み判定・音量スケール復元・24-bit FLAC 保存・専用タグ・中断再開の処理はすべてライブラリ側に実装されているため、Python から呼び出しても CLI と完全に同じ結果が得られます。**

進捗はコールバック関数へ通知し、ログは `voisolate` と `audio_separator` ロガー（既定は `NullHandler`）へ出力します。

### 単一ファイルの前処理・抽出 (`separate_file`)

```python
from voisolate import separate_file

result = separate_file('voice_01.wav', references=['./candidate_bgm_and_songs'])
print(result.output_path, result.sample_rate, result.frames, result.reference_applied)
```

### モデルと参照特徴量を保持したデータセット一括処理・ステム分離 (`Separator`)

`with` 文で `Separator` を使用すると、参照音源のインデックスと2つの分離モデルをメモリ上に保持したまま複数の入力を連続処理できます。  
VRAM が不足する環境では、待機側のモデルを自動でシステム RAM へ退避して交互に実行します。

```python
from voisolate import ProgressUpdate, Separator


def on_detail(update: ProgressUpdate) -> None:
    print(update.stage, update.step, update.completed, update.total, update.unit, update.status)


# データセットのボイス一括前処理（候補 BGM 逆位相減算 ＋ 並列 Roformer）
with Separator(
    mode='ensemble',
    references=['./candidate_bgm_and_songs'],
    on_progress_detail=on_detail,
) as separator:
    first = separator.separate_file('voice_scene_01.wav', output_dir='clean_dataset')
    second = separator.separate_file('voice_scene_02.wav', output_dir='clean_dataset')

# 参照音源なしでの既存楽曲のボーカル抽出＋インスト作成
with Separator(mode='ensemble') as separator:
    song_result = separator.separate_file('song.flac', stem='both')
```

### NumPy 配列のインメモリ処理 (`separate`)

ファイルへ書き出さず `float32` の波形配列（モノラルは1次元、複数チャンネルは `(サンプル数, チャンネル数)` の2次元）のまま声とインストを受け取る場合は `separate()` を使用します。

```python
import soundfile as sf
from voisolate import separate

audio, sample_rate = sf.read('song.flac', dtype='float32', always_2d=True)
result = separate(audio, sample_rate, mode='ensemble', stem='both')
vocals, instrumental = result.vocals, result.instrumental
```

### 参照音源の波形減算だけを行う場合 (`Canceller`・`ReferenceTracks`)

分離モデルの取得やロードを行わず、サンプルレートとチャンネル数を保ったまま波形減算だけを実行する場合は `cancel_file()`・`cancel()`・`Canceller` を使用します。  
声のみの音源を減算して BGM だけを抽出する場合や、複数ステムに分かれた同一 BGM を `ReferenceTracks` で束ねて減算する場合に利用できます。

```python
from voisolate import Canceller, ReferenceTracks

# 声のみの音源を参照にして混合データから声を減算し、BGM だけを抽出する例
with Canceller(['clean_voice_only.wav']) as canceller:
    bgm_only = canceller.cancel_file('mixed_voice_and_bgm.wav', 'isolated_bgm.wav')

# ステレオとサラウンドなど時間軸の揃った複数ステムを1つの参照音源として束ねる例
multi_stem_bgm = [ReferenceTracks(['bgm_stereo_stem.wav', 'bgm_surround_stem.wav'])]
with Canceller(multi_stem_bgm) as canceller:
    pre_cleaned = canceller.cancel_file('voice_recording.wav', 'voice_bgm_subtracted.wav')
```

> [!NOTE]  
> `Canceller(..., is_aggressive=True)` を指定すると、残す音への音色変化を許容して参照成分の除去を優先するモードになります。  
> 音色が変わる場合があるため、通常は既定値（`is_aggressive=False`）のまま利用することをおすすめします。

### 出力パスの解決と専用タグの読み取り

```python
from voisolate import is_processed_audio, output_path_for, read_voisolate_tags

path = output_path_for('song.flac', mode='ensemble', stem='inst')
tags = read_voisolate_tags('voice_01.voisolate-ensemble.flac')
already_done = is_processed_audio(path)
```

## 開発

```bash
uv sync
uv run task lint       # Ruff リンターと Pyright 型検査
uv run task format     # Ruff フォーマッター
uv run task test       # 単体テストの実行
uv run voisolate --help
```

合成データの生成・評価用のコードは `evaluation/` に配置しています。

## ライセンス

[MIT License](https://github.com/Aivis-Project/Voisolate/blob/refs/heads/master/License.txt)

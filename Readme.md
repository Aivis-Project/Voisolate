<!-- omit in toc -->
# Voisolate

**Crystal-clear voice isolation via reference cancellation and Mel-Band Roformer.**

[![PyPI](https://img.shields.io/pypi/v/voisolate?color=blue)](https://pypi.org/project/voisolate/)
[![Python](https://img.shields.io/pypi/pyversions/voisolate)](https://pypi.org/project/voisolate/)
[![ci](https://github.com/Aivis-Project/Voisolate/actions/workflows/ci.yml/badge.svg)](https://github.com/Aivis-Project/Voisolate/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/Aivis-Project/Voisolate/blob/refs/heads/master/License.txt)

<img src="https://raw.githubusercontent.com/Aivis-Project/Voisolate/refs/heads/master/assets/overview-en.png" alt="Voisolate Two-Stage Hybrid Architecture for TTS/ASR Dataset Preprocessing and High-Quality Vocal/Instrumental Separation" width="840"><br>

> [!TIP]  
> **🇯🇵 日本語版 README はこちら: [Readme_Japanese.md](https://github.com/Aivis-Project/Voisolate/blob/refs/heads/master/Readme_Japanese.md)**

**A Python library and CLI built primarily as a high-purity speech preprocessing pipeline for TTS / ASR datasets, and equally capable as a standalone Mel-Band Roformer frontend for vocal extraction and instrumental creation.**

- **Primary use case: TTS / ASR dataset preprocessing**
  - When voice recordings contain noisy background music or songs and you have the candidate BGM or song files on hand, drop them into a folder and pass `-r / --reference`. Unused tracks can stay in the folder; Voisolate indexes and matches only what actually plays.
  - Matched tracks are canceled via phase inversion before neural separation, separator-attenuated vocal levels are restored to their natural scale, and remaining compression residue together with unmatched BGM spans and sound effects (SFX) are cleaned up by a parallel **Mel-Band Roformer** ensemble.
- **Secondary use cases: vocal extraction, instrumental creation, and BGM isolation**
  - Without reference audio, Voisolate works out of the box as a Mel-Band Roformer frontend to extract vocals from songs or remove vocals to create clean instrumentals (`--stem inst` / `--stem both`).
  - If you have an isolated voice/vocal track and a mixed recording with BGM, passing the voice track to `-r` with `-m subtract` cancels the voice and isolates the BGM alone.

> [!NOTE]  
> Voisolate is not an officially supported Aivis Project product.

- [Overview & Key Features](#overview--key-features)
- [Use Cases](#use-cases)
- [How It Works](#how-it-works)
- [Installation](#installation)
- [CLI Usage](#cli-usage)
- [Choosing Reference Audio](#choosing-reference-audio)
- [Python API](#python-api)
- [Development](#development)
- [License](#license)

## Overview & Key Features

**Neural vocal separation models alone face a hard ceiling when preparing speech datasets from voice recordings mixed with loud BGM, vocal songs, and sound effects.**

When a single source separation model is forced to strip heavy accompaniment, sound effects, or overlapping songs all by itself, two problems consistently degrade the extracted speech:

1. **Harsh, metallic vocal degradation**
   - Aggressive spectral masking shaves off natural vocal harmonics and introduces phase distortion.
   - This leaves a thin, "sizzling" or metallic texture in the high frequencies that directly harms TTS and ASR model training.
2. **Singing bleed from vocal songs**
   - When a song with vocals plays behind the target speaker, a neural separator treats the background singer as vocals too.
   - As a result, background singing remains mixed into your training data.

**Voisolate overcomes both limits with a parameter-free two-stage hybrid pipeline:**

- **Stage 1: Automatic Reference Matching & Phase Cancellation**
  - Put any candidate BGM or song files (instrumental or vocal) that might be playing behind your voice data into a folder and pass `-r`. You do not need to sort out unused tracks or align timestamps manually.
  - Voisolate detects where each track plays, follows volume ducking and fades, and cancels matched music linearly in the waveform domain before any neural model touches the audio.
- **Stage 2: Automatic Level Restoration & Parallel Mel-Band Roformer `min_fft` Ensemble**
  - After matched music is largely removed in Stage 1, Voisolate cleans up lossy codec residue (AAC, MP3, Ogg Vorbis, etc.) together with unmatched BGM spans and sound effects (SFX) in one pass.
  - It runs two complementary Mel-Band Roformer specialists (**Big Beta 7** for BGM, accompaniment, and SFX separation, and **Bleed Suppressor** for codec residue and bleed suppression) in parallel, combines their spectra via frequency-wise minimum magnitude (`min_fft`), and restores internal separator attenuation so extracted voices keep a consistent, natural volume scale.

## Use Cases

### 1. TTS / ASR Dataset Preprocessing Pipeline (Primary)

Extract clean, harmonic-rich speech from voice data backed by BGM, vocal songs, and SFX. Combining folder-based reference phase cancellation (`-r`) with parallel Mel-Band Roformer cleanup preserves natural vocal timbre without high-frequency sizzle.

### 2. Standalone Mel-Band Roformer Frontend for Vocal Extraction & Instrumental Creation

Without `--reference`, Voisolate runs directly on existing songs as a parallel Mel-Band Roformer `min_fft` frontend. You can extract clean vocals (`--stem vocals`, default), remove vocals to create instrumentals (`--stem inst`), or save both stems at once (`--stem both`) in a single command.

### 3. Reverse Subtraction to Extract BGM from a Voice + BGM Mix

In cases where you possess both a clean voice-only (or vocal-only) recording and a mixed track containing that voice plus BGM, pass the clean voice to `-r` with `-m subtract`. Voisolate cancels the voice in the waveform domain and isolates the BGM alone at its original sample rate and channel count.

## How It Works

### Stage 1: Automatic Reference Matching & Adaptive Subtraction

<img src="https://raw.githubusercontent.com/Aivis-Project/Voisolate/refs/heads/master/assets/reference-subtraction-en.png" alt="Stage 1: Candidate BGM and song folder indexing, sub-sample phase cancellation on matched spans, and clean hand-off of unmatched spans and SFX to Stage 2" width="840"><br>

1. **Fast Candidate Indexing**
   - Voisolate extracts compact 20 Hz band features from every file in your `--reference` paths.
   - Dozens of full-length soundtrack and song files can be searched quickly without holding raw waveforms in memory.
2. **Sub-Sample Waveform Alignment**
   - Candidate matches are verified on the actual waveform to determine exact start offsets, continuous scene spans, loops, edit cuts, and subtle playback clock drift.
3. **Fade-Tracking & Voice-Safe Linear Filtering**
   - Short adaptive linear filters follow volume ducking, fades, and stereo/5.1ch mix differences while preventing the filter from cancelling the uncorrelated foreground voice.
   - Spans with no matching reference and uncorrelated sound effects pass untouched into Stage 2.

### Stage 2: Parallel Mel-Band Roformer Ensemble, Level Restoration & Streaming

<img src="https://raw.githubusercontent.com/Aivis-Project/Voisolate/refs/heads/master/assets/roformer-ensemble-en.png" alt="Stage 2: Parallel Big Beta 7 and Bleed Suppressor combined via min_fft with automatic level restoration, constant RAM streaming, and stem outputs" width="840"><br>

- **No Serial Stacking Artifacts**
  - Chaining multiple separation models one after another multiplies high-frequency loss.
  - Parallel inference with `min_fft` rejects any noise, SFX, or codec residue suppressed by either specialist while preserving vocal harmonics agreed upon by both.
- **Automatic Volume Scale Compensation**
  - Underlying separator backends attenuate outputs whenever input peaks exceed `0.9`.
  - Voisolate tracks and inverts this scaling factor per stage so extracted voices maintain consistent natural levels and instrumental differencing (`input - vocals`) stays amplitude-accurate.
- **Constant Memory for Multi-Hour Audio**
  - Long recordings are split on model-aligned 20-minute windows with overlap blending, and `min_fft` synthesis, instrumental differencing, and 24-bit FLAC encoding all stream block by block.
  - Recordings over 2 hours run comfortably within 24 GB of RAM.
- **Crash-Safe Stage Resume**
  - Intermediate float32 stage files are kept in a locked hidden work folder next to the output until final FLAC writing finishes.
  - If a batch is interrupted by `Ctrl+C` or an out-of-memory kill, re-running the exact same command resumes from completed stages automatically.

## Installation

**Voisolate requires Python 3.13 or later.**  
Audio and video containers are decoded through the FFmpeg libraries bundled with PyAV, so installing an external `ffmpeg` binary on your system is not required.

### Install from PyPI

```bash
pip install -U voisolate
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv add voisolate
```

To run the CLI directly as an isolated tool:

```bash
uv tool install voisolate
```

### Run from Source Repository

```bash
git clone https://github.com/Aivis-Project/Voisolate.git
cd Voisolate
uv sync
uv run voisolate -i voice_data.wav -r ./candidate_bgm/
```

> [!IMPORTANT]  
> **Installing PyTorch with CUDA on Windows (`pip install`)**  
> Running `uv sync` inside this repository automatically installs the CUDA 13.0 build of PyTorch on Windows x64 and Linux x64.  
> When installing via `pip install voisolate` on Windows, PyPI serves the CPU-only wheel of PyTorch by default (Linux wheels on PyPI bundle CUDA). On Windows with an NVIDIA GPU, install a CUDA-enabled PyTorch build first by following the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

> [!NOTE]  
> **Supported Accelerators & First-Run Model Cache**  
> - Model inference runs on **NVIDIA GPUs (CUDA)**, **Apple Silicon (MPS)**, or **CPU** (an NVIDIA GPU is strongly recommended for dataset batches and long recordings). Reference matching and linear cancellation always run in parallel on multi-core CPU.
> - PyTorch 2.8.0 or later is supported (on Apple Silicon, `audio-separator` 0.47+ requires PyTorch 2.13 or later, and Voisolate runs 5-second chunks on MPS to bound attention memory within roughly -40 dB of the default schedule).
> - Model weights are downloaded automatically on first use into `~/.cache/voisolate/` (or `$XDG_CACHE_HOME/voisolate/`). Override this directory via `VOISOLATE_CACHE_DIR`, `--cache-dir`, or the `cache_dir` argument in Python.
> - Temporary float32 WAV stage files are written next to the output during processing, so ensure free disk space proportional to the input audio duration.

## CLI Usage

**Pass your voice recordings (and an optional folder of candidate BGM / songs) to build clean speech datasets, or pass songs directly to extract vocals and instrumentals.**

```bash
# [Primary] Preprocess noisy voice data for TTS/ASR by pre-canceling matching BGM/songs from a candidate folder
voisolate -i ./raw_voice_dataset/ -r ./candidate_bgm_and_songs/ -o ./clean_voice_dataset/

# Standalone vocal/speech extraction without reference tracks (saves voice_01.voisolate-ensemble.flac next to input)
voisolate -i voice_01.wav

# Remove vocals from an existing song to create an instrumental (--stem inst), or save both vocals and inst (--stem both)
voisolate -i song.flac --stem inst
voisolate -i song.flac --stem both
```

Other common CLI options (specify only what you need):

```bash
# Process multiple folders in one batch (folders are scanned one level deep)
voisolate -i ./recordings_day1/ -i ./recordings_day2/ -r ./bgm_candidates/

# Faster source separation with Big Beta 7 only
voisolate -i recording.wav -m separate

# Light bleed and noise suppression with Bleed Suppressor only
voisolate -i clean_speech.wav -m denoise

# Reverse application: subtract a known clean voice-only track from a mixed track to isolate the BGM only
voisolate -i mixed_voice_and_bgm.wav -m subtract -r clean_voice_only.wav

# Overwrite existing outputs from original audio (-f) and keep intermediate stage files (.1-subtract, .2-separate, .3-denoise)
voisolate -i voice_01.wav -r ./bgm_candidates/ -f --keep-intermediate

# Apply another mode to an output file that Voisolate already produced
voisolate -i voice_01.voisolate-ensemble.flac -m separate --reprocess
```

### Processing Modes (`-m / --mode`)

| Mode | Pipeline | Best Suited For |
| --- | --- | --- |
| `ensemble` (default) | Optional reference subtraction, followed by parallel **Big Beta 7** + **Bleed Suppressor** combined via `min_fft` | TTS / ASR dataset preprocessing and high-purity vocal or instrumental separation |
| `separate` | Optional reference subtraction, followed by **Big Beta 7** vocal separation only | Stripping BGM and accompaniment when faster turnaround matters |
| `denoise` | Optional reference subtraction, followed by **Bleed Suppressor** noise reduction only | Speech or vocals already mostly isolated with slight room noise or bleed |
| `subtract` | Linear reference cancellation only (no neural model is downloaded or run) | Pure waveform subtraction preserving original sample rate and channels (e.g., subtracting clean voice to isolate BGM) |

`--reference` is optional for `ensemble`, `separate`, and `denoise`, and required for `subtract`.  
If `--reference` is provided but no track matches an input file, Voisolate prints a warning: model modes continue extracting with the neural pipeline, whereas `subtract` skips that input rather than writing an unchanged copy.

### Inputs, Outputs, and Formats

#### Accepted Media

`-i / --input` and `-r / --reference` accept individual files or folders (repeatable). Folders are scanned one level deep (non-recursive) for common audio and video containers (`wav`, `flac`, `mp3`, `m4a`, `aac`, `ogg`, `opus`, `mp4`, `mkv`, `webm`, `mov`, `ts`, `m2ts`, and more).

#### 24-bit FLAC Output

All outputs are written as lossless 24-bit FLAC without intermediate integer quantization. Peak normalization is applied only if the output waveform exceeds `1.0`.

#### Sample Rate and Channels

Model modes (`ensemble`, `separate`, `denoise`) automatically downmix multichannel audio (such as 5.1ch) to stereo and output **44.1 kHz stereo**. Pass `--match-input-format` if you need the saved file converted back to the input's sample rate and channel count (information lost during stereo 44.1 kHz processing is not restored). `subtract` always preserves the input's exact sample rate, frame count, and channels.

#### Output File Naming

Output files are named by appending the mode and optional stage suffixes to the input filename:

```text
voice_01.wav
├── voice_01.voisolate-ensemble.flac               (extracted voice / vocals; default)
├── voice_01.voisolate-ensemble-inst.flac          (input minus extracted vocals; --stem inst or both)
├── voice_01.voisolate-ensemble.1-subtract.flac    (--keep-intermediate, when -r matched)
├── voice_01.voisolate-ensemble.2-separate.flac    (--keep-intermediate, Big Beta 7 stage)
└── voice_01.voisolate-ensemble.3-denoise.flac     (--keep-intermediate, Bleed Suppressor stage)
```

> [!TIP]  
> **Automatic Duplicate & Reprocessing Protection**  
> Input folders can safely mix raw recordings and `.voisolate-*` outputs. Voisolate detects its own outputs by filename and by dedicated Vorbis comment tags inside the FLAC (`VOISOLATE_VERSION`, `VOISOLATE_MODE`, `VOISOLATE_STEM`, `VOISOLATE_REFERENCE`), so even renamed or moved outputs are never accidentally processed twice unless you pass `--reprocess`.  
> Inputs whose expected output FLAC already exists are also skipped automatically unless you pass `-f / --force`.

## Choosing Reference Audio

**Pass any original audio files that you want subtracted from your input via `-r / --reference`.**

You can drop an entire soundtrack or BGM archive into one folder without checking which tracks play in each voice file. Unmatched candidates are ignored automatically, and spans where an unlisted BGM or SFX plays are still cleaned up by Stage 2.

Reference subtraction works on both instrumental BGM and vocal songs, including theme songs and insert songs with singing. References do not need to match the input duration, start time, sample rate, or channel layout, and fade-ins or fade-outs are tracked automatically.

If you have a dry voice-only recording and a mixed version with BGM, pass the dry voice recording as `-r` with `-m subtract` to remove the voice and keep only the BGM.

> [!WARNING]  
> **Use the exact same recording, and never pass the signal you want to keep into `--reference`.**  
> - Different performances, live arrangements, or cover versions of a song do not share the same waveform and will not cancel.  
> - Linear cancellation removes whatever matches `--reference`. When extracting speech, ensure the target speaker's voice is not mixed into the reference file; when isolating BGM via `-m subtract`, pass only the clean voice track as the reference.

## Python API

**The Python API shares the exact same naming, FLAC tagging, stage resumption, level restoration, and streaming logic as the CLI.**

Progress updates are delivered via callbacks, and log messages are emitted to the `voisolate` and `audio_separator` loggers (`NullHandler` by default).

### Preprocess a Single Voice File (`separate_file`)

```python
from voisolate import separate_file

result = separate_file('voice_01.wav', references=['./candidate_bgm_and_songs'])
print(result.output_path, result.sample_rate, result.frames, result.reference_applied)
```

### Batch Dataset Preprocessing or Stem Extraction with Shared Model Weights (`Separator`)

Keep `Separator` open in a `with` block to reuse indexed references and keep both Roformer models resident across an entire dataset. If GPU VRAM is tight, Voisolate automatically offloads the idle model to system RAM and swaps on demand.

```python
from voisolate import ProgressUpdate, Separator


def on_detail(update: ProgressUpdate) -> None:
    print(update.stage, update.step, update.completed, update.total, update.unit, update.status)


with Separator(
    mode='ensemble',
    references=['./candidate_bgm_and_songs'],
    on_progress_detail=on_detail,
) as separator:
    first = separator.separate_file('voice_scene_01.wav', output_dir='clean_dataset')
    second = separator.separate_file('voice_scene_02.wav', output_dir='clean_dataset')

# Standalone music vocal + instrumental separation without references
with Separator(mode='ensemble') as separator:
    song_result = separator.separate_file('song.flac', stem='both')
```

### In-Memory NumPy Waveform Processing (`separate`)

Pass a `float32` NumPy array (`(samples,)` for mono or `(samples, channels)` for multichannel) to keep `float32` waveforms in memory without writing output files:

```python
import soundfile as sf
from voisolate import separate

audio, sample_rate = sf.read('song.flac', dtype='float32', always_2d=True)
result = separate(audio, sample_rate, mode='ensemble', stem='both')
vocals, instrumental = result.vocals, result.instrumental
```

### Linear Reference Cancellation Only (`Canceller` & `ReferenceTracks`)

When you only need sample-accurate waveform subtraction without downloading or loading neural models (for example, pre-canceling BGM at native sample rate or subtracting a clean voice stem to isolate BGM), use `cancel_file()`, `cancel()`, or `Canceller`. Use `ReferenceTracks` when a single reference piece is split across time-aligned stems (such as separate stereo and surround stems of the same soundtrack):

```python
from voisolate import Canceller, ReferenceTracks

with Canceller(['clean_voice_only.wav']) as canceller:
    bgm_only = canceller.cancel_file('mixed_voice_and_bgm.wav', 'isolated_bgm.wav')

multi_stem_bgm = [ReferenceTracks(['bgm_stereo_stem.wav', 'bgm_surround_stem.wav'])]
with Canceller(multi_stem_bgm) as canceller:
    pre_cleaned = canceller.cancel_file('voice_recording.wav', 'voice_bgm_subtracted.wav')
```

> [!NOTE]  
> `Canceller(..., is_aggressive=True)` enables a stronger per-band fitting mode that prioritizes reference removal over preserving the remaining signal. Because it can color timbre, keep the default (`is_aggressive=False`) unless you have compared both outputs on your material.

### Naming and Tag Helpers

```python
from voisolate import is_processed_audio, output_path_for, read_voisolate_tags

path = output_path_for('song.flac', mode='ensemble', stem='inst')
tags = read_voisolate_tags('voice_01.voisolate-ensemble.flac')
already_done = is_processed_audio(path)
```

## Development

```bash
uv sync
uv run task lint       # Ruff linter + Pyright strict type check
uv run task format     # Ruff formatter
uv run task test       # pytest suite
uv run voisolate --help
```

Synthetic data generation and evaluation scripts live under `evaluation/`.

## License

[MIT License](https://github.com/Aivis-Project/Voisolate/blob/refs/heads/master/License.txt)

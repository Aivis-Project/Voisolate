# Voisolate

A Python library and CLI that extracts vocals and speech from audio as cleanly as possible.  
Point it at your files and the default pipeline runs: source separation (Big Beta 7) combined with noise suppression (Bleed Suppressor).  
If you have the original recordings of the BGM or songs playing behind your voice data, pass them as references and Voisolate cancels the matching audio before the models run, which removes far more than separation alone.

The main use case is building speech datasets for TTS and ASR from noisy sources that mix background music, sound effects, or other voices with the voice you want.  
It also works for isolating vocals for remixing, and for the reverse: removing the vocals to produce an instrumental.

The Japanese version of this document is [Readme.md](Readme.md).

> [!NOTE]  
> Voisolate is not an officially supported Aivis Project product.

## Installation

Voisolate requires Python 3.13 or 3.14. Audio decoding uses the FFmpeg libraries bundled with PyAV, so an external `ffmpeg` command is not required.  
To run from the repository:

```bash
uv sync
uv run voisolate -i recording.wav
```

To install it as a library elsewhere, build and install the wheel:

```bash
uv build --wheel
uv pip install dist/voisolate-1.0.0-py3-none-any.whl
```

Model inference runs on NVIDIA GPUs, Apple Silicon (MPS), or the CPU. A GPU is recommended for long recordings.  
Reference matching and cancellation always run on the CPU.  
Cancellation reserves one CPU core when choosing its worker count. Actual concurrency depends on the stage and available audio segments.  
`uv sync` installs the CUDA 13.0 build of PyTorch on Windows x64 and Linux x64.  
With `pip install`, the PyTorch wheel for Linux bundles CUDA, but the Windows wheel is CPU-only, so install a CUDA build first by following the [PyTorch instructions](https://pytorch.org/get-started/locally/).  
PyTorch 2.8.0 or later is supported with no upper bound (on Apple Silicon, audio-separator 0.47 and later require 2.13 or later).  
On Apple Silicon (MPS) the models run on 5-second chunks to keep the attention working memory small (the output differs from the default by about -40dB).

The separation models are downloaded on first use into `~/.cache/voisolate/` (or `$XDG_CACHE_HOME/voisolate/` when `XDG_CACHE_HOME` is set). You can override the cache location with `VOISOLATE_CACHE_DIR`, the CLI `--cache-dir` option, or the Python API `cache_dir` argument.  
Audio is written to temporary float32 WAV files during processing, so free disk space proportional to the input length is required.  
RAM usage does not grow with the input length, so recordings longer than two hours can be processed on a machine with about 24GB of RAM.

## CLI

```bash
# Extract vocals with the default mode (ensemble); saves recording.voisolate-ensemble.flac next to the input
voisolate -i recording.wav

# Process several files or folders at once (folders are scanned one level deep)
voisolate -i /audio/session-a -i /audio/session-b

# Cancel known BGM or songs first by passing a candidate folder or files (repeatable)
voisolate -i voice_recording.wav -r /audio/candidate_bgm

# Choose a mode
voisolate -i recording.wav -m separate
voisolate -i recording.wav -m denoise
voisolate -i mixed_voice_and_bgm.wav -m subtract -r clean_voice_only.wav

# Collect outputs in one folder and regenerate existing outputs
voisolate -i /audio/recordings -o /audio/processed -f

# Save both vocals and the instrumental, or only the instrumental
voisolate -i song.flac --stem both
voisolate -i song.flac --stem inst

# Apply another mode to a file Voisolate already produced
voisolate -i recording.voisolate-ensemble.flac -m separate --reprocess
```

### Modes

Select with `-m / --mode`. The default is `ensemble`.

| Mode | Processing | Suited to |
| --- | --- | --- |
| `ensemble` (default) | Source separation + noise suppression: extracts vocals with Big Beta 7, then combines the result with Bleed Suppressor's output so that background music, sound effects, and bleed left by either model alone are removed | Most recordings; slower, but the cleanest result |
| `separate` | Source separation only: vocal extraction with Big Beta 7 | When removing music and ambience is enough and speed matters |
| `denoise` | Noise suppression only: Bleed Suppressor keeps the voice and reduces noise and bleed | Recordings where the voice is already clear and only some noise remains |
| `subtract` | Cancel the matched reference audio only, without any model | When you want the raw difference from the reference |

References are optional for `ensemble` / `separate` / `denoise`; when given, the matching audio is cancelled before the models run.  
`subtract` requires at least one reference and exits with an error at startup if none can be loaded.  
If references are given but nothing in the input matches, a warning is printed; model modes continue with extraction, and `subtract` skips that input.

### Inputs and outputs

`-i / --input` accepts files and folders and can be repeated.  
Folders are scanned one level deep for audio and video files (WAV, FLAC, MP3, M4A, OGG, MKV, MP4, and so on); subfolders are not entered.  
The same file reached through several paths is processed once.

Outputs are 24-bit FLAC files named after the input with `.voisolate-<mode>` appended.  
Without `-o / --output`, each output is saved next to its input file.

```text
recording.wav
→ recording.voisolate-ensemble.flac          (vocals)
→ recording.voisolate-ensemble-inst.flac     (instrumental, with --stem inst or both)
```

`--stem` selects what to save: `vocals` (default), `inst` (the input minus the extracted vocals), or `both`.  
`subtract` has no notion of vocals versus instrumental, so `--stem` does not apply and a single file with the reference removed is saved.

Model modes downmix multichannel input to stereo automatically and always output 44.1 kHz stereo.  
Pass `--match-input-format` to convert the output back to the input sample rate and channel count (information lost in processing is not recovered).  
`subtract` keeps the input sample rate and channel count as they are.

`--keep-intermediate` also saves the audio after each stage next to the final output.  
Stage numbers keep the files in processing order when sorted by name.

```text
recording.voisolate-ensemble.1-subtract.flac    (after reference cancellation, when -r was given and matched)
recording.voisolate-ensemble.2-separate.flac    (Big Beta 7 output)
recording.voisolate-ensemble.3-denoise.flac     (Bleed Suppressor output)
recording.voisolate-ensemble.flac               (final output)
```

### Skipping processed audio and reprocessing

Input folders may contain both original recordings and files Voisolate produced; a normal run never processes the latter.  
Produced files are recognised by name (containing `.voisolate-`) and by dedicated tags inside the FLAC, so renamed or moved files are still recognised.  
Inputs whose expected output already exists are also skipped without running inference.

- `-f / --force` regenerates existing outputs from the original recordings
- `--reprocess` takes files Voisolate produced as inputs and applies the selected mode again. The original is kept and the result is saved with the suffix stacked, e.g. `recording.voisolate-ensemble.voisolate-separate.flac`

When one file fails during a batch, the remaining files are still processed and the summary at the end lists succeeded, skipped, and failed counts.  
The exit code is 1 if any file failed. Running again skips the completed inputs and processes only the failed ones.

When processing stops partway (an error, Ctrl+C, or the process being killed for running out of memory), the audio of the completed stages stays in a hidden folder `.<input name>.voisolate-<mode>.work/` next to the output.  
Running the same command again reuses those completed stages as long as the input, references, and mode are unchanged, and processes only the remaining stages. The folder is removed automatically once the final outputs are saved.

### Tags written to FLAC

Only the following four tags are written. Input paths and names, timestamps, and internal model settings are never recorded.

| Key | Value |
| --- | --- |
| `VOISOLATE_VERSION` | Voisolate version |
| `VOISOLATE_MODE` | Processing mode |
| `VOISOLATE_STEM` | `vocals` / `inst` (`subtracted` for `subtract` outputs) |
| `VOISOLATE_REFERENCE` | `applied` (reference audio was actually cancelled) / `none` (no reference, or nothing matched) |

### Choosing references

`-r / --reference` takes the original recordings of sounds that may play somewhere inside the input and that you want removed.  
Instrumental BGM, soundtracks, theme songs, and vocal insert songs all cancel cleanly when the original track is provided.  
References do not need to match the input in length, and unused tracks in a reference folder are harmless.  
Voisolate searches the whole input for matching positions, determines the spans where the same source continues, and follows volume changes and fades while cancelling.

Use the same recording that was actually mixed into the input.  
A different performance of the same song does not match, and its differences may leak into the output.  
If the voice you want to keep is also part of the reference recording, it is cancelled too.

Reference cancellation alone has a ceiling, and the residue grows with lossy compression of the source material.  
It is therefore positioned as a pre-processing step that lightens the load on the models that follow.

## Python API

The library implements the same rules as the CLI (output naming, processed-file detection, FLAC writing, tags), so applications calling it get identical results.

Use `separate_file()` for a single file.  
When the output path is omitted, the file is saved next to the input with the CLI naming.

```python
from voisolate import separate_file

result = separate_file('recording.wav', references=['music.wav'])
print(result.output_path, result.sample_rate, result.frames)
```

Share a `Separator` to process several inputs with the same mode.  
Both models stay loaded between inputs, and leaving the `with` block releases the models and temporary files.  
Pass a callable as `on_progress` to receive the stage name and input name.

```python
from voisolate import Separator

with Separator(mode='ensemble', references=['music.wav'], on_progress=print) as separator:
    first = separator.separate_file('first.wav', stem='both')
    second = separator.separate_file('second.wav', output_dir='processed')
```

Pass `on_progress_detail` to receive progress within each stage.  
`ProgressUpdate.completed` and `total` count actual search windows, inference chunks, or written samples, as indicated by `unit`.  
A `total` of `None` means the total is unknown; `status='completed'` marks completion.  
Updates with a `step` describe work within a stage, so completing a step does not complete the entire stage.

```python
from voisolate import ProgressUpdate, Separator


def report(update: ProgressUpdate) -> None:
    print(update.stage, update.step, update.completed, update.total, update.unit, update.status)


with Separator(references=['music.wav'], on_progress_detail=report) as separator:
    result = separator.separate_file('recording.wav')
```

The CLI uses the same updates to display stage percentages and counts, including for a single input file.  
Overall progress counts completed files, and the time display shows actual elapsed time.

The library never writes to stdout or stderr on its own.  
Progress goes to the callbacks above, and log records go to the `voisolate` and `audio_separator` loggers, so whether and where they appear is up to the application's `logging` configuration (nothing is shown by default).

Use `separate()` for NumPy arrays.  
Pass float32 audio, one-dimensional for mono or `(samples, channels)` for multichannel.  
The result keeps float32 precision and exposes the waveforms as `vocals` and `instrumental`.

```python
import soundfile as sf
from voisolate import separate

audio, sample_rate = sf.read('recording.wav', dtype='float32', always_2d=True)
result = separate(audio, sample_rate, mode='denoise', stem='both')
vocals, instrumental = result.vocals, result.instrumental
```

`output_path_for()` and `read_voisolate_tags()` expose the CLI naming and tag rules.

```python
from voisolate import output_path_for, read_voisolate_tags

path = output_path_for('recording.wav', mode='ensemble', stem='inst')
tags = read_voisolate_tags('recording.voisolate-ensemble.flac')
```

### Reference cancellation only

`cancel_file()`, `cancel()`, and `Canceller` cancel only the audio matching the references.  
They keep the input sample rate, sample count, and channel count, and skip model download and loading.

```python
from voisolate import cancel_file

result = cancel_file('input.wav', 'output.wav', references=['music.wav'])
```

Use `ReferenceTracks` to treat time-aligned recordings of the same source (a stereo and a 5.1 version, for example) as one reference.  
`is_aggressive=True` enables a stronger mode that prioritises removal over preserving the remaining voice; since it can change the voice quality, keep the default unless you have compared the results.

```python
from voisolate import Canceller, ReferenceTracks

references = [ReferenceTracks(['main-stereo.wav', 'main-surround.wav'])]
with Canceller(references) as canceller:
    result = canceller.cancel_file('voice_recording.wav', 'voice.wav')
```

## Development

```bash
uv sync
uv run task lint    # linter and type checker (with auto-fix)
uv run task format  # formatter
uv run task test    # tests
uv run voisolate --help
```

Data generation and evaluation code lives in `evaluation/` and is kept out of the distributed package.

## License

[MIT License](License.txt)

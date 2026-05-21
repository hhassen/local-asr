# transcriber — local CLI

Transcribe one audio file end-to-end on your laptop or a single GPU box.
Output is multi-format (`.srt`, `.vtt`, `.txt`, `.jsonl`, `.json`) and the
run is checkpointed — Ctrl+C, re-run the same command, and you resume from
the last completed segment.

See [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md) for the module-level
data flow.

---

## Install

System dependency: **ffmpeg** must be on `PATH`.

```bash
brew install ffmpeg                  # macOS
sudo apt-get install ffmpeg          # Debian / Ubuntu
```

Python deps. The `setup.py` is incomplete today (see issue #3 in the root
README), so install the extras manually:

```bash
cd src/transcriber
pip install -e .

# ASR backends (install only the one(s) you'll use)
pip install qwen-asr                 # for Qwen3-ASR
pip install omnilingual-asr          # for facebook/omniASR-CTC-300M

# Diarization (optional, only if you use --diarize)
pip install pyannote.audio==3.4.0 scipy
```

> The `requirements.txt` in this directory pins a CUDA torch build
> (`torch==2.6.0+cu124`). It does **not** work on macOS. The code itself
> supports CUDA, MPS (Apple Silicon), and CPU — let pip resolve `torch`
> normally if you're on a Mac.

For diarization you also need:

1. A Hugging Face token with access to
   <https://huggingface.co/pyannote/speaker-diarization-3.1> and
   <https://huggingface.co/pyannote/segmentation-3.0> (accept the user
   agreement on both gated repos).
2. Export it:
   ```bash
   export HF_TOKEN=hf_xxxxxxxxxxxxxxxxx       # bash / zsh
   $env:HF_TOKEN="hf_xxxxxxxxxxxxxxxxx"       # PowerShell
   ```

---

## Install via Docker (recommended on macOS)

A `Dockerfile` lives in this directory. CPU-only — Apple Silicon's Metal
GPU is not exposed inside Docker Desktop, so MPS is unavailable in the
container. Use this for portability; for max speed on a Mac, install
natively (above) so MPS kicks in.

```bash
# From repo root
docker build -t local-transcriber src/transcriber

# Run — mount a host dir at /work so audio in / outputs out cross the boundary
mkdir -p work
cp /path/to/audio.mp3 work/

docker run --rm \
  -v "$PWD/work:/work" \
  local-transcriber /work/audio.mp3

# With diarization (needs HF_TOKEN — see "Install" above for the gated repos)
docker run --rm \
  -v "$PWD/work:/work" \
  -e HF_TOKEN=hf_xxxxxxxxxxxxxxxxx \
  local-transcriber /work/audio.mp3 --diarize --num-speakers 2
```

Notes:

- `HF_HOME` is set to `/work/.hf-cache` inside the container, so model
  downloads (Qwen3-ASR-0.6B is ~1.2 GB, pyannote ~500 MB) persist on the
  host bind mount across runs.
- The container `ENTRYPOINT` is `python /app/main.py` — anything after the
  image name is forwarded as CLI args.
- The `omnilingual-asr` install is commented out in the Dockerfile because
  of the `infer_omniasr` import bug (see root README issue #1). Uncomment
  the line and rebuild only after that file rename is applied.

---

## Usage

```
python main.py <audio_file> [options]
```

| Option | Default | What it does |
|--------|---------|--------------|
| `--model MODEL_ID` | `Qwen/Qwen3-ASR-0.6B` | HuggingFace model ID. Must be a key of `MODEL_REGISTRY` in `transcriber/model.py`. |
| `--device DEVICE` | auto-detect | Force `cuda` / `mps` / `cpu`. Auto-detect prefers `cuda` > `mps` > `cpu`. |
| `--language LANG` | auto (Qwen) / required (omniASR) | For Qwen: a name string like `"English"`, `"French"`, `"Arabic"`. For omniASR-CTC: a flores code like `"eng_Latn"`, `"arb_Arab"`. |
| `--diarize` | off | Run pyannote speaker diarization first; transcribe each turn. Produces `<audio>.speaker.json`. |
| `--num-speakers N` | unset | Exact speaker count hint (improves diarization). |
| `--min-speakers N` | unset | Minimum speaker count hint. |
| `--max-speakers N` | unset | Maximum speaker count hint. |
| `--keep-checkpoint` | off | Don't delete `<audio>.checkpoint.json` and `<audio>.diarization.json` after a successful run. |

### Examples

```bash
# Simplest case
python main.py interview.mp3

# Force French + CPU
python main.py podcast.mp3 --language French --device cpu

# Diarized two-speaker debate
python main.py debate.mp3 --diarize --num-speakers 2

# omniASR-CTC requires explicit flores language code
python main.py news.wav --model facebook/omniASR-CTC-300M --language arb_Arab
```

> **Heads-up — known bug:** selecting `--model facebook/omniASR-CTC-300M`
> currently fails with `ImportError: No module named 'transcriber.infer_omniasr'`
> because `main.py:109` imports `transcriber.infer_omniasr` but the file is
> named `transcriber/infer_ctc.py`. Workaround until fixed: `cp infer_ctc.py
> infer_omniasr.py` inside `transcriber/`.

---

## Outputs

All written next to the input audio:

| File | Format | Notes |
|------|--------|-------|
| `<audio>.srt` | SubRip subtitles | Appended chunk-by-chunk, valid mid-run. |
| `<audio>.vtt` | WebVTT | Header written once on first chunk. |
| `<audio>.txt` | Plain text | Space-joined words. |
| `<audio>.jsonl` | One JSON object per segment | Canonical timestamped output. Includes `language` field. |
| `<audio>.json` | Pretty-printed JSON array | Built from `.jsonl` at the end of a successful run. |
| `<audio>.speaker.json` | Speaker-grouped turns | Only written with `--diarize`. See ARCHITECTURE.md §"Speaker-merged transcript" for shape. |

### Intermediate files (deleted on success unless `--keep-checkpoint`)

| File | Purpose |
|------|---------|
| `<audio>.checkpoint.json` | `{"done": [...], "language": ..., "srt_index": ...}` — resume state. |
| `<audio>.diarization.json` | Cached pyannote turn list. Survives across resumes so diarization runs at most once. |

---

## Tuning knobs (in `transcriber/audio.py`)

| Constant | Default | Effect |
|----------|---------|--------|
| `SR` | 16 000 | Sample rate. Both backends expect 16 kHz mono. Do not change. |
| `FULL_CONTEXT_MAX_SEC` | 60 | Files ≤ this go through the model in a single pass (best quality). |
| `TARGET_SEG_SEC` | 20 | Ideal length of one segment when splitting long audio. |
| `SEARCH_SEC` | 3 | Half-width of the silence-search window around each target cut. |
| `MAX_TURN_SEC` | 20 | Speaker turns (in diarized mode) longer than this get silence-split. |

The cut-point logic mirrors the segmented mode of `antirez/qwen-asr`:
compute RMS energy in 0.1 s frames, then for each target cut scan ±SEARCH_SEC
and cut at the lowest-energy frame.

---

## Adding a new ASR backend

1. Add a row to `MODEL_REGISTRY` in `transcriber/model.py`:
   ```python
   "my-org/my-model": "mytag",
   ```
2. Add a `_load_mytag(model_id, device)` loader to `model.py` returning
   `(model, "mytag")`. Use lazy import for the backend package.
3. Add `transcriber/infer_mytag.py` exposing
   ```python
   def infer_mytag(pcm, model, forced_language) -> tuple[list[dict], str | None]:
       ...
   ```
   where each segment dict is `{"word": str, "start": float, "end": float}`
   with chunk-relative timestamps in seconds.
4. Add a dispatch branch in `main.py` (alongside the existing `model_type
   == "qwen"` / `"omniasr"` branches).

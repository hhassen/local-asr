# local-asr

Arabic-focused Automatic Speech Recognition (ASR) toolkit. Three independent
components living under one repo:

| Component | What it does | Where it runs |
|-----------|--------------|---------------|
| [`src/transcriber/`](src/transcriber/) | Local CLI: transcribe an audio file end-to-end, with optional speaker diarization | Your laptop / a single GPU box |
| [`src/benchmark/`](src/benchmark/) | Multi-model benchmark on the **QASR** Arabic dataset, fanned out across AWS Batch | AWS (S3 + Batch) |
| [`src/benchmark_tn/`](src/benchmark_tn/) | Benchmark on the Tunisian-Arabic HF dataset `linagora/linto-dataset-audio-ar-tn` (streamed) | Any GPU box with HF access |

The three components share **model wrappers** (Qwen3-ASR, omniASR-CTC, Whisper)
but are otherwise independent — different entry points, different requirements
files, different Docker images. There is no shared library yet.

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the module-level data flow.

---

## Models supported

| Backend tag | HF / model card | Package | Notes |
|-------------|-----------------|---------|-------|
| `qwen` | `Qwen/Qwen3-ASR-0.6B` / `1.7B` | [`qwen-asr`](https://pypi.org/project/qwen-asr/) | Built-in language auto-detect. Word-level timestamps require the `Qwen3-ForcedAligner-0.6B` companion (not available for Arabic). |
| `omniasr` (CTC) | `facebook/omniASR-CTC-300M` / `1B` | [`omnilingual-asr`](https://pypi.org/project/omnilingual-asr/) | No auto-detect — language must be supplied as a flores code (`arb_Arab`, `eng_Latn`, ...). No native timestamps. |
| `omniasr` (LLM) | `omniASR_LLM_300M_v2` / `1B_v2` | [`omnilingual-asr`](https://pypi.org/project/omnilingual-asr/) | Benchmark-only (not wired into the local CLI). Best accuracy, highest RTF. |
| Whisper | `openai/whisper-small/medium/large-v2` | `transformers` | Benchmark-only. |

Current best WER on QASR (43 recordings, 21.7 h) — see
[`src/benchmark/results.txt`](src/benchmark/results.txt):

```
omniASR_LLM_1B     WER 0.255   CER 0.140   RTF 7.09
omniASR_CTC_1B     WER 0.275   CER 0.131   RTF 2.11
Qwen3-ASR-0.6B     WER 0.367   CER 0.188   RTF 0.76
whisper-medium     WER 0.468   CER 0.312   RTF 2.08
whisper-small      WER 0.707   CER 0.497   RTF 0.77
```

---

## Quick start — local transcription

```bash
# 1. Install ffmpeg (system dep)
brew install ffmpeg                                # macOS
sudo apt-get install ffmpeg                        # Debian/Ubuntu

# 2. Install Python deps (see src/transcriber/README.md for caveats)
cd src/transcriber
pip install -e .
pip install qwen-asr pyannote.audio==3.4.0 scipy   # not all in setup.py yet

# 3. Run it
python main.py path/to/audio.mp3
python main.py path/to/audio.mp3 --diarize --num-speakers 2
```

Outputs are written next to the input file: `audio.srt`, `audio.vtt`,
`audio.txt`, `audio.jsonl`, `audio.json`, and `audio.speaker.json` when
diarization is on. Ctrl+C to pause; re-run the same command to resume.

Full CLI reference: [`src/transcriber/README.md`](src/transcriber/README.md).

---

## Quick start — benchmarks

### QASR (AWS Batch)

```bash
cd src/benchmark

# Build and push the three per-family images first
docker build -f Dockerfile.qwen    -t asr-bench-qwen    .
docker build -f Dockerfile.whisper -t asr-bench-whisper .
docker build -f Dockerfile.omni    -t asr-bench-omni    .

# Fan out N recordings × all models onto Batch
python submit_benchmark.py \
  --region        eu-west-3 \
  --job_queue     asr-bench-queue \
  --bucket        s3-qasr-dataset \
  --audio_prefix  qasr/processed/audio/ \
  --xml_prefix    qasr/processed/transcript/ \
  --metrics_prefix s3://s3-qasr-dataset/qasr/benchmarks/run=NNN \
  --num_audios    50

# Aggregate when jobs finish
python analysis.py --metrics_s3 s3://s3-qasr-dataset/qasr/benchmarks/run=NNN
```

Full instructions: [`src/benchmark/README.md`](src/benchmark/README.md).

### Tunisian Arabic (HuggingFace streaming dataset)

```bash
cd src/benchmark_tn
docker build -f Dockerfile.qwen -t asr-bench-tn-qwen .
docker run --rm -e HF_TOKEN=hf_xxx asr-bench-tn-qwen \
  python run_bench.py
```

Full instructions: [`src/benchmark_tn/README.md`](src/benchmark_tn/README.md).

---

## Repository layout

```
local-asr/
├── README.md                  ← you are here
├── ARCHITECTURE.md            ← module diagrams + data flow
├── requirements.txt           ← (only boto3 today — needs cleanup, see below)
└── src/
    ├── transcriber/           ← local CLI
    │   ├── README.md
    │   ├── main.py            ← CLI entry point
    │   ├── setup.py
    │   ├── requirements.txt
    │   └── transcriber/
    │       ├── model.py       ← model registry + loaders
    │       ├── audio.py       ← ffmpeg decode + silence-aware segmentation
    │       ├── infer_qwen.py  ← Qwen3-ASR inference adapter
    │       ├── infer_ctc.py   ← omniASR-CTC inference adapter
    │       ├── diarize.py     ← pyannote.audio speaker diarization
    │       ├── speaker_merge.py ← merge ASR words with diarization turns
    │       ├── stitch.py      ← chunk-relative → file-absolute timestamps
    │       ├── output.py      ← incremental SRT/VTT/TXT/JSONL writer
    │       └── state.py       ← checkpoint store for pause/resume
    ├── benchmark/             ← QASR benchmark on AWS Batch
    │   ├── README.md
    │   ├── run_bench.py       ← one rec × one model (runs inside container)
    │   ├── submit_benchmark.py ← fan-out (runs locally)
    │   ├── analysis.py        ← aggregate results across recordings/models
    │   ├── speaker_diarization.py ← side experiment, pyannote vs simple_diarizer
    │   ├── terminate.py       ← mass-kill stuck Batch jobs
    │   ├── results.txt        ← last full-run summary
    │   ├── requirements.txt
    │   ├── Dockerfile.qwen
    │   ├── Dockerfile.whisper
    │   └── Dockerfile.omni
    └── benchmark_tn/          ← Tunisian-Arabic benchmark
        ├── README.md
        ├── run_bench_tn.py    ← single-script: stream HF dataset + score
        ├── requirements_tn.txt
        ├── Dockerfile.qwen
        ├── Dockerfile.omni
        └── results.txt
```

---

## Known issues / TODO

Surface-level cleanup the next maintainer should plan for. None of these are
blocking — the pipeline runs.

1. **Runtime bug** — `src/transcriber/main.py:109` imports
   `transcriber.infer_omniasr`, but the file is named `infer_ctc.py`.
   Selecting `--model facebook/omniASR-CTC-300M` will raise `ImportError`.
   Fix: rename the file (or add an `infer_omniasr.py` shim).
2. **Root `requirements.txt`** only contains `boto3`. Either delete it or
   make it the canonical "install everything" entry point.
3. **`src/transcriber/setup.py`** declares `torch / transformers / accelerate
   / numpy` but the code also needs `qwen-asr`, `pyannote.audio`, `scipy`,
   and optionally `omnilingual-asr`. `pip install -e .` does not produce a
   working install.
4. **`src/transcriber/requirements.txt`** pins `torch==2.6.0+cu124`, which
   does not resolve on macOS/MPS even though `model.py` supports MPS.
5. **`src/benchmark/analayze_benchmark.py`** is an empty file with a typo
   in the name. The real analyzer is `analysis.py`. Safe to delete.
6. **`diarize.py` docstring** only documents the Windows PowerShell
   `$env:HF_TOKEN=...` syntax. Add Bash / Zsh equivalent.
7. **`src/benchmark/speaker_diarization.py`** loads
   `pyannote/speaker-diarization@2.1`, but `transcriber/diarize.py` loads
   `pyannote/speaker-diarization-3.1`. Pick one.
8. **`src/benchmark_tn/run_bench_tn.py`** has hardcoded `MODELS`, `DEVICE`,
   `OUTPUT_JSONL`. The QASR `run_bench.py` uses argparse — align them.
9. **Duplicated `load_model` / `build_asr`** between `benchmark/run_bench.py`
   and `benchmark_tn/run_bench_tn.py`. Extract to a shared module.
10. **`src/benchmark/terminate.py`** hardcodes `us-east-1` and
    `asr-bench-queue`. Move to argparse.
11. **No tests** — `.gitignore` excludes `src/transcriber/tests/test_audio.py`
    but no `tests/` directory exists.

# benchmark_tn — Tunisian-Arabic benchmark

A single-file script that streams the
[`linagora/linto-dataset-audio-ar-tn`](https://huggingface.co/datasets/linagora/linto-dataset-audio-ar-tn)
Tunisian-Arabic dataset from Hugging Face, runs ASR sample-by-sample, and
appends per-sample results to JSONL. Designed for environments where you
can't pre-download the dataset (memory / disk constrained).

See [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md#3-the-tunisian-arabic-benchmark)
for context.

---

## Files

| File | Purpose |
|------|---------|
| `run_bench_tn.py` | Single-file benchmark — no argparse, no S3. Constants at the top. |
| `requirements_tn.txt` | `datasets`, `tqdm`, `jiwer`, `soundfile`. |
| `Dockerfile.qwen` | CUDA 12.1 + venv + `torch torchaudio` + `qwen-asr`. |
| `Dockerfile.omni` | CUDA 12.1 + `torch==2.2.2+cu121` + `omnilingual-asr` + `transformers==4.42.4` + libcudart.so.12→13 symlink hack. |
| `results.txt` | Last manual aggregation. |

---

## What it does

1. Loads the dataset in **streaming mode** (`streaming=True`) — memory
   stays flat regardless of dataset size.
2. Loads the model(s) listed in the `MODELS` constant at the top of
   `run_bench_tn.py` (`Qwen3-ASR-0.6B` by default).
3. For each sample:
   - Skip if audio > 60 s (configurable in code).
   - Write the audio array to a temp WAV.
   - `model.transcribe_batch([wav_path])` → hypothesis.
   - Compute per-sample WER + CER with `jiwer`.
   - Append a JSON object to `asr_results_live.jsonl`, **`flush()` after
     every write** so a Ctrl+C leaves a durable, parseable file.
4. `gc.collect()` every 10 samples to keep Python heap in check.

No aggregation step is wired in — once the JSONL is written, average the
metrics yourself (a one-liner with `pandas` or `jq`).

---

## Configuration

Everything is hardcoded at the top of `run_bench_tn.py`:

```python
MODELS       = ["Qwen3-ASR-0.6B"]
DEVICE       = "cpu"
BATCH_SIZE   = 1
OUTPUT_JSONL = "asr_results_live.jsonl"
FINAL_JSON   = "asr_results_final.json"   # defined but unused
```

To change device or model: edit the file. (Issue #8 in the root README —
should be moved to argparse to match `benchmark/run_bench.py`.)

The dataset config is also hardcoded:

```python
load_dataset(
    "linagora/linto-dataset-audio-ar-tn",
    "Youtube_DiwanFM",        # subset name
    split="train",
    streaming=True,
)
```

---

## Build & run

```bash
cd src/benchmark_tn

# Pick the image matching the model family
docker build -f Dockerfile.qwen -t asr-bench-tn-qwen .
# or
docker build -f Dockerfile.omni -t asr-bench-tn-omni .

# Need an HF token — the linagora dataset is public, but rate-limited
# without auth.
docker run --rm --gpus all \
  -e HF_TOKEN=hf_xxxxxxxxxxxxxxxxxxx \
  -v "$PWD/out:/app/out" \
  asr-bench-tn-qwen \
  python run_bench.py
```

Inside the container, `run_bench.py` is `run_bench_tn.py` (renamed by the
`COPY` in the Dockerfile). The JSONL lands at `/app/asr_results_live.jsonl`.
Bind-mount a host directory to keep it.

---

## Output format

`asr_results_live.jsonl` — one JSON object per (sample × model):

```json
{
  "index": 17,
  "model": "Qwen3-ASR-0.6B",
  "reference": "السلام عليكم ورحمة الله",
  "hypothesis": "السلام عليكم ورحمت الله",
  "wer": 0.25,
  "cer": 0.067,
  "timestamp": "2026-05-21T12:34:56.789012"
}
```

> **Note:** WER and CER here are *per-sample, unnormalised*. Compare
> against the QASR pipeline ([`../benchmark/`](../benchmark/)) which
> applies Arabic normalisation (Alef variants, Teh Marbuta, diacritic
> stripping) **before** scoring. Numbers from the two pipelines are not
> directly comparable without applying the same normalisation step here.

---

## Quick aggregation

There's no `analysis.py` for this one. A throwaway snippet:

```python
import json, statistics
rows = [json.loads(l) for l in open("asr_results_live.jsonl")]
by_model = {}
for r in rows:
    by_model.setdefault(r["model"], []).append(r)

for m, rs in by_model.items():
    print(f"{m}  WER={statistics.mean(r['wer'] for r in rs):.3f}  "
          f"CER={statistics.mean(r['cer'] for r in rs):.3f}  n={len(rs)}")
```

Last manually-computed numbers ([`results.txt`](results.txt)):

```
Qwen3-ASR-0.6B   WER 0.590   CER 0.227
```

---

## Caveats

- `Dockerfile.omni` symlinks `libcudart.so.12` → `libcudart.so.13` because
  the omniASR wheel hardcodes `.so.13` on a CUDA-12.1 base. Remove the
  workaround once the upstream wheel is rebuilt.
- The model-loader inside `run_bench_tn.py` duplicates `build_asr` from
  `../benchmark/run_bench.py`. See issue #9 in the root README — extract
  a shared module.

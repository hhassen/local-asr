# Architecture

This document walks through how the three components are wired internally.
For a quick "what is this repo", see [`README.md`](README.md). For per-component
usage, see the `README.md` inside each `src/<component>/` directory.

---

## 1. The local transcriber pipeline

End-to-end flow when you run `python main.py audio.mp3 --diarize`:

```
                    ┌──────────────────────────────────────────────┐
                    │                  main.py                     │
                    │  parse args, orchestrate, print progress     │
                    └──────────────────────────────────────────────┘
                              │
       ┌──────────────────────┼───────────────────────────────────┐
       ▼                      ▼                                   ▼
┌─────────────┐       ┌──────────────┐                  ┌──────────────────┐
│ state.py    │       │ model.py     │                  │ audio.py         │
│ Checkpoint  │       │ load_model() │                  │ decode_audio()   │
│ Store       │       │ (registry)   │                  │ segment_audio()  │
└─────────────┘       └──────────────┘                  │ segment_audio_   │
       ▲                      │                         │   diarized()     │
       │                      │ ┌─────────┐             └──────────────────┘
       │                      │ │ qwen?   │                       │
       │                      └─┤ omniasr?├──────┐                │
       │                        └─────────┘     ▼                ▼
       │                                ┌──────────────┐  ┌────────────────┐
       │                                │ infer_qwen   │  │ diarize.py     │
       │                                │ infer_ctc    │  │ (pyannote.     │
       │                                │  (= omniasr) │  │  audio 3.4.0)  │
       │                                └──────────────┘  └────────────────┘
       │                                       │                  │
       │     per-chunk loop                    │                  │
       │     ┌─────────────────────────────────┘                  │
       │     ▼                                                    │
       │  ┌──────────────────┐                                    │
       │  │ stitch.py        │                                    │
       │  │ apply_offset()   │  ← shift chunk-relative timestamps │
       │  └──────────────────┘    to absolute file position       │
       │     │                                                    │
       │     ▼                                                    │
       │  ┌──────────────────┐                                    │
       └──┤ output.py        │                                    │
          │ IncrementalWriter│  ← appends to .srt/.vtt/.txt/.jsonl│
          └──────────────────┘    after every chunk               │
               │                                                  │
               ▼                                                  ▼
       ┌──────────────────┐                            ┌──────────────────┐
       │ jsonl_to_json()  │                            │ speaker_merge.py │
       └──────────────────┘                            │ merge ASR with   │
                                                       │ diarization turns│
                                                       └──────────────────┘
                                                                  │
                                                                  ▼
                                                       ┌──────────────────┐
                                                       │  .speaker.json   │
                                                       └──────────────────┘
```

### Three segmentation modes (chosen automatically)

| Mode | When | What it does |
|------|------|--------------|
| **Full context** | `--no-diarize` AND `duration ≤ FULL_CONTEXT_MAX_SEC` (60 s) | One segment, the whole file. Best quality. |
| **Segmented** | `--no-diarize` AND `duration > 60 s` | Splits at silence-low points near every `TARGET_SEG_SEC` (20 s) with a `±SEARCH_SEC` (3 s) silence-search window. No overlap, no dedup. |
| **Diarized** | `--diarize` | Cuts at speaker turn boundaries first. Turns longer than `MAX_TURN_SEC` (20 s) get silence-split inside the turn. |

Constants live in [`src/transcriber/transcriber/audio.py`](src/transcriber/transcriber/audio.py).

### How resume works

```
audio.mp3
  ├── audio.checkpoint.json        ← {"done": [0,1,2,...], "language": "Arabic", "srt_index": 42}
  ├── audio.diarization.json       ← cached pyannote turns (so resume skips diarization)
  ├── audio.srt                    ← appended chunk-by-chunk
  ├── audio.vtt
  ├── audio.txt
  ├── audio.jsonl                  ← canonical timestamped output
  ├── audio.json                   ← built at the end from .jsonl
  └── audio.speaker.json           ← built at the end if --diarize
```

- `CheckpointStore` is `audio.checkpoint.json`. It tracks which segment indices
  are done, the detected language, and the next subtitle index for SRT
  continuity. It's flushed to disk after every chunk via `mark_done()`.
- Resuming re-loads `audio.jsonl` so `speaker_merge` has the full word list
  even if half the run is from a previous invocation.
- Diarization is expensive, so its output is cached separately in
  `audio.diarization.json`. The cache is deleted at the end of a successful
  run unless `--keep-checkpoint` is set.

### Model loading boundary

[`model.py`](src/transcriber/transcriber/model.py) is the **single place** that
knows which Python package backs which HF model ID:

```python
MODEL_REGISTRY = {
    "Qwen/Qwen3-ASR-0.6B":        "qwen",      # → pip install qwen-asr
    "facebook/omniASR-CTC-300M":  "omniasr",   # → pip install omnilingual-asr
}
```

Adding a new model means: (a) adding a row here, (b) writing
`infer_<tag>.py` that exposes `infer_<tag>(pcm, model, forced_language)`,
(c) wiring it into the dispatch in `main.py`. Neither backend uses the HF
`AutoModel` API — both packages have their own loaders.

### Inference function contract

Both `infer_qwen` and `infer_omniasr` (file: `infer_ctc.py`) return the same
shape so the rest of the pipeline doesn't branch:

```python
def infer(pcm: np.ndarray, model, forced_language: str | None)
    -> tuple[list[{"word": str, "start": float, "end": float}], str | None]
```

When no aligner / no native timestamps are available, the fallback is a
single segment with `start=0, end=chunk_duration_sec`. `stitch.apply_offset`
then shifts those to file-absolute time.

---

## 2. The QASR benchmark on AWS Batch

```
                 ┌────────────────────────────────────────┐
                 │            submit_benchmark.py         │   (your laptop)
                 │  list audios in S3, fan out 1 job per  │
                 │  (rec_id × model) onto Batch           │
                 └────────────────────────────────────────┘
                                  │
                                  ▼
                 ┌────────────────────────────────────────┐
                 │              AWS Batch queue           │
                 │  job_definition picked from per-family │
                 │  Docker image:                         │
                 │    asr-bench-qwen    (Qwen3-ASR)       │
                 │    asr-bench-omni    (omniASR CTC/LLM) │
                 │    asr-bench-whisper (HF Whisper)      │
                 └────────────────────────────────────────┘
                                  │
            ┌─────────────────────┼─────────────────────┐
            ▼                     ▼                     ▼
       run_bench.py          run_bench.py          run_bench.py     (containers)
       (rec=A, qwen)         (rec=A, omni)         (rec=B, whisper)
            │                     │                     │
            └─────────────────────┴─────────────────────┘
                                  │
                                  ▼
            ┌─────────────────────────────────────────────┐
            │              s3://bucket/.../               │
            │      run=NNN/model=<m>/rec=<id>.metrics.json│
            │      run=NNN/model=<m>/rec=<id>.rows.json   │
            └─────────────────────────────────────────────┘
                                  │
                                  ▼
                       ┌──────────────────────┐
                       │     analysis.py      │      (your laptop, when done)
                       │  aggregate WER/CER/  │
                       │  RTF across recs &   │
                       │  WMER buckets        │
                       └──────────────────────┘
```

### What runs inside one Batch job (`run_bench.py`)

1. `s3_download_key` audio + XML transcript for the given `rec_id`
2. `parse_qasr_xml` → per-segment `Segment(start, end, ref, WMER, ...)`
3. For each segment: `ffmpeg -ss … -t …` → 16 kHz mono `.wav`
4. Build batches of `--batch_size` segments → `BaseASR.transcribe_batch(wav_paths)`
5. Apply Arabic normalisation (NFC, strip diacritics, Alef → ا, Teh Marbuta → ه)
6. Compute **length-weighted** WER/CER across all segments and per **WMER bucket**
   (0-5, 5-10, 10-20, 20-30, 30+ — WMER is the dataset-provided drift metric)
7. Capture `peak_vram_mb` (`torch.cuda.max_memory_allocated` — reset *before*
   model load so it covers weights + activations) and wall-clock RTF
8. Upload two artefacts to S3:
   - `rec={rec_id}.metrics.json` — aggregated metrics for this rec/model
   - `rec={rec_id}.rows.json` — per-segment ref / hyp / error rows

### Per-family Docker images

Each model family has incompatible pinned deps (`transformers` version,
`torch` build), so they get their own image:

| Image | Bases on | Adds |
|-------|---------|------|
| `Dockerfile.qwen`    | `nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04` | venv + `torch torchaudio` + `qwen-asr` |
| `Dockerfile.whisper` | same | `torch==2.2.2+cu121` + `transformers==4.42.4` + `accelerate==0.33.0` |
| `Dockerfile.omni`    | same | `torch==2.2.2+cu121` + `omnilingual-asr` + `transformers==4.42.4` + `sentencepiece` |

`build_asr(model_name, ...)` inside `run_bench.py` uses lazy imports so a
missing library for another family doesn't break the image being used.

### Idempotency

`submit_benchmark.py` always passes `--skip_if_exists` to the container.
`run_bench.py` does a `s3.head_object` on the target metrics key first; if
the object exists, the job returns immediately. This makes Step Functions
retries and `submit_benchmark.py` re-runs safe.

---

## 3. The Tunisian-Arabic benchmark

`src/benchmark_tn/run_bench_tn.py` is a single-file script — no argparse,
no S3, no Batch. It:

1. `datasets.load_dataset("linagora/linto-dataset-audio-ar-tn",
   "Youtube_DiwanFM", split="train", streaming=True)` — streaming so memory
   stays flat regardless of dataset size.
2. For each sample: write audio to a temp WAV, run `transcribe_batch`,
   compute per-sample WER/CER, append a JSON object to
   `asr_results_live.jsonl` (`f_out.flush()` after every line so the file
   is durable mid-run).
3. `gc.collect()` every 10 samples.
4. Samples longer than 60 s are skipped.

There is no aggregation step — `results.txt` is computed by hand.

It duplicates the model-loader logic from `benchmark/run_bench.py`. See
issue #9 in the root README's TODO list.

---

## Data formats

### Per-segment ASR output (`audio.jsonl`)

```json
{"word": "السلام عليكم", "start": 1.23, "end": 2.89, "language": "Arabic"}
```

One JSON object per line. `word` is misnamed historically — when the
ForcedAligner is loaded it really is a word; otherwise it's the full text of
the segment.

### Speaker-merged transcript (`audio.speaker.json`)

```json
[
  {
    "speaker": "SPEAKER_00",
    "turn_id": 0,
    "start": 0.8,
    "end": 7.4,
    "text": "joined transcript for this turn",
    "words": [
      {"speaker": "SPEAKER_00", "word": "...", "start": 0.8, "end": 1.2},
      ...
    ]
  }
]
```

Each turn collects consecutive segments assigned (by max time overlap) to the
same speaker. Turns of the same speaker separated by ≤ 1.0 s are merged
([`speaker_merge.py:67`](src/transcriber/transcriber/speaker_merge.py)).

### Benchmark metrics (`rec={id}.metrics.json`)

```json
{
  "rec_id": "0010E262-...",
  "model": "Qwen3-ASR-0.6B",
  "device": "cuda",
  "precision": "fp16",
  "runtime_s": 152.3,
  "rtf": 0.76,
  "peak_vram_mb": 2845.1,
  "n_segments": 442,
  "total_audio_s": 1820.5,
  "global_wer": 0.367,
  "global_cer": 0.188,
  "avg_segment_wer": 0.391,
  "avg_segment_cer": 0.203,
  "by_wmer_bucket": {
    "0-5":   {"n_segments": 366, "global_wer": 0.341, ...},
    "5-10":  {"n_segments": 8,   "global_wer": 0.415, ...},
    ...
  }
}
```

`global_*` are length-weighted across segments;
`avg_segment_*` are simple means (diagnostic only — biased by short
segments).

# benchmark — QASR Arabic benchmark on AWS Batch

Fan out N recordings × M models onto AWS Batch, compute length-weighted
WER/CER + WMER-bucket breakdown + runtime/RTF + peak VRAM per recording,
write everything to S3, aggregate later.

See [`../../ARCHITECTURE.md`](../../ARCHITECTURE.md#2-the-qasr-benchmark-on-aws-batch)
for the end-to-end picture.

---

## What's QASR?

The [QCRI Arabic ASR](https://arabicspeech.org/qasr/) dataset — Arabic
broadcast news. Each recording comes with an XML transcript that has:

- Word-level reference text (Arabic, with diacritics)
- Pre-aligned segments with `AWD` (average word duration), `PMER`, and
  **`WMER`** (drift / mis-alignment metric provided by the dataset)

We use `WMER` as a difficulty signal — buckets (`0-5`, `5-10`, `10-20`,
`20-30`, `30+`) let us see which models degrade most on the hardest
segments.

The XML layout we read:

```
<corpus>
  <body>
    <segments annotation_id="transcript_align">
      <segment id="..." starttime="..." endtime="..." AWD="..." WMER="..." PMER="...">
        <element type="word">...</element>
        <element type="punct">,</element>
        ...
      </segment>
      ...
    </segments>
  </body>
</corpus>
```

---

## Files

| File | Purpose |
|------|---------|
| `submit_benchmark.py` | Runs on your laptop. Lists audio files in S3, submits one Batch job per `(rec_id × model)` combo. |
| `run_bench.py` | Runs inside a Batch container. Downloads one audio+XML, slices segments with ffmpeg, batch-infers, computes metrics, uploads two artefacts to S3. |
| `analysis.py` | Runs on your laptop after Batch jobs finish. Aggregates `*.metrics.json` across recordings and models, prints global + WMER-bucket tables, optional CSV export. |
| `speaker_diarization.py` | Side experiment — runs either `pyannote/speaker-diarization@2.1` or `simple_diarizer` over a set of S3 audios, writes RTTMs locally. Not part of the main benchmark loop. |
| `terminate.py` | Mass-terminate all jobs in the queue (any state). Hardcoded `us-east-1` / `asr-bench-queue` — edit before use. |
| `results.txt` | Last full-run summary (table format). |
| `Dockerfile.qwen` / `Dockerfile.whisper` / `Dockerfile.omni` | One image per model family — pinned `torch` / `transformers` versions differ between families. |

---

## Models registered

`build_asr(model_name, ...)` in `run_bench.py` accepts:

| Model name | HF / model card | Image |
|------------|-----------------|-------|
| `omniASR_CTC_300M` | `omniASR_CTC_300M_v2` | `Dockerfile.omni` |
| `omniASR_CTC_1B` | `omniASR_CTC_1B_v2` | `Dockerfile.omni` |
| `omniASR_LLM_300M` | `omniASR_LLM_300M_v2` | `Dockerfile.omni` |
| `omniASR_LLM_1B` | `omniASR_LLM_1B_v2` | `Dockerfile.omni` |
| `whisper-small` | `openai/whisper-small` | `Dockerfile.whisper` |
| `whisper-medium` | `openai/whisper-medium` | `Dockerfile.whisper` |
| `whisper-large-v2` | `openai/whisper-large-v2` | `Dockerfile.whisper` |
| `Qwen3-ASR-0.6B` | `Qwen/Qwen3-ASR-0.6B` | `Dockerfile.qwen` |
| `Qwen3-ASR-1.7B` | `Qwen/Qwen3-ASR-1.7B` | `Dockerfile.qwen` |

The fan-out list in `submit_benchmark.py` doesn't include
`Qwen3-ASR-1.7B` or `whisper-large-v2` by default — edit `MODELS` and
`JOB_DEFINITION_BY_MODEL` there if you want them.

Job definitions referenced by `submit_benchmark.py`:

```python
JOB_DEFINITION_BY_MODEL = {
    "omniASR_CTC_300M": "asr-bench-omni:2",
    "omniASR_CTC_1B":   "asr-bench-omni:2",
    "omniASR_LLM_300M": "asr-bench-omni:2",
    "omniASR_LLM_1B":   "asr-bench-omni:2",
    "whisper-small":    "asr-bench-whisper:2",
    "whisper-medium":   "asr-bench-whisper:2",
    "Qwen3-ASR-0.6B":   "asr-bench-qwen:2",
}
```

The `:2` suffix is the Batch job definition revision — bump when you
publish a new container.

---

## S3 layout

```
s3://<bucket>/
  qasr/processed/
    audio/      ← <rec_id>.wav        # input audio
    transcript/ ← <rec_id>.xml        # input QASR XML
  qasr/benchmarks/
    run=<NNN>/
      model=<model_name>/
        rec=<rec_id>.metrics.json     # output: aggregated metrics
        rec=<rec_id>.rows.json        # output: per-segment ref/hyp rows
```

`run=NNN` is your run identifier — bump for every fresh benchmark sweep
so the analysis script can group by run.

---

## Build & push containers

```bash
cd src/benchmark

# Build
docker build -f Dockerfile.qwen    -t asr-bench-qwen    .
docker build -f Dockerfile.whisper -t asr-bench-whisper .
docker build -f Dockerfile.omni    -t asr-bench-omni    .

# Push to ECR (replace <acct>, <region>)
aws ecr get-login-password --region <region> | \
  docker login --username AWS --password-stdin <acct>.dkr.ecr.<region>.amazonaws.com

for img in asr-bench-qwen asr-bench-whisper asr-bench-omni; do
  docker tag $img:latest <acct>.dkr.ecr.<region>.amazonaws.com/$img:latest
  docker push <acct>.dkr.ecr.<region>.amazonaws.com/$img:latest
done
```

Register / update job definitions in Batch to point at the new image
URIs. Bump `:N` in `JOB_DEFINITION_BY_MODEL` to match.

---

## Run a benchmark

### Fan out

```bash
python submit_benchmark.py \
  --region          eu-west-3 \
  --job_queue       asr-bench-queue \
  --bucket          s3-qasr-dataset \
  --audio_prefix    qasr/processed/audio/ \
  --xml_prefix      qasr/processed/transcript/ \
  --metrics_prefix  s3://s3-qasr-dataset/qasr/benchmarks/run=003 \
  --audio_ext       .wav \
  --xml_ext         .xml \
  --device          cuda \
  --precision       fp16 \
  --batch_size      8 \
  --num_audios      50
```

This submits `len(MODELS) × num_audios` jobs — 7 × 50 = 350 by default.
All jobs are tagged `--skip_if_exists`, so re-running after a partial
failure is safe.

### Run one job locally (debug)

```bash
docker run --rm --gpus all \
  -e AWS_REGION=eu-west-3 \
  -v ~/.aws:/root/.aws:ro \
  asr-bench-qwen \
  python run_bench.py \
    --model Qwen3-ASR-0.6B \
    --rec_id 0010E262-0FE5-4E70-A9F6-1DBA282726C9 \
    --bucket s3-qasr-dataset \
    --audio_prefix qasr/processed/audio/ \
    --xml_prefix qasr/processed/transcript/ \
    --metrics_out_prefix s3://s3-qasr-dataset/qasr/benchmarks/run=debug/model=Qwen3-ASR-0.6B/ \
    --device cuda --precision fp16 --batch_size 8
```

### Aggregate when jobs finish

```bash
python analysis.py \
  --metrics_s3 s3://s3-qasr-dataset/qasr/benchmarks/run=003 \
  --region     eu-west-3 \
  --export_csv
```

Prints:
- **Global table** — WER, CER, RTF, total hours, recording count per model
  (restricted to recordings that completed across *all* models, so
  comparisons are apples-to-apples).
- **WMER-bucket table** — same metrics restricted to each difficulty
  bucket, per model.

With `--export_csv`, writes `benchmark_results.csv` in the cwd.

### Kill stuck jobs

```bash
python terminate.py   # edits the region/queue constants at the top first
```

Scans `SUBMITTED / PENDING / RUNNABLE / STARTING / RUNNING` and terminates
everything in the configured queue.

---

## Environment variables consumed at runtime

| Variable | Read by | Default | Effect |
|----------|---------|---------|--------|
| `OMNI_LANG_CODE` | omniASR-LLM branch of `build_asr` | `arb_Arab` | Flores language code passed to `pipe.transcribe(..., lang=...)`. CTC variants do **not** read this — they don't take a language arg. |
| `WHISPER_FORCE_AR` | Whisper branch of `build_asr` | `1` | If `1`, prepends Arabic `forced_decoder_ids` to constrain decoding to Arabic transcription. |
| `BENCH_SCRIPT_VERSION` | `run_bench.py` | `unknown` | Echoed into `metrics.json` for run provenance. Set in the Dockerfile or Batch job definition. |

---

## Metric definitions

Length-weighted vs. average-segment:

- **`global_wer = total_edit_distance / total_ref_words`** across all
  segments in the recording (or across all recordings, in `analysis.py`).
  This is the metric to compare models on.
- **`avg_segment_wer = mean(WER(seg_i))`** — simple per-segment mean.
  Diagnostic only; biased by short segments and by segments with empty refs.

Both are computed *after* Arabic normalisation:

1. Unicode NFC
2. Strip tashkeel / diacritics (`U+064B–U+065F`) and tatweel (`U+0640`)
3. Alef variants (`أإآٱ`) → bare Alef `ا`
4. Teh Marbuta `ة` → Heh `ه`
5. Collapse whitespace

Punctuation tokens (`AR_PUNCT` set in `run_bench.py`) are attached to the
preceding word during XML parsing rather than dropped, so they participate
in WER as expected.

---

## Side experiment — `speaker_diarization.py`

Standalone — compares pyannote vs. `simple_diarizer` on a slice of QASR
audios.

```bash
python speaker_diarization.py \
  --framework pyannote \
  --bucket s3-qasr-dataset \
  --audio_prefix qasr/processed/audio/ \
  --xml_prefix qasr/processed/transcript/ \
  --hf_token $HF_TOKEN \
  --device cuda \
  --num_audios 20
```

Writes one `.rttm` per audio under `--workdir` (default
`/tmp/speaker_diarization_work/results/`). No metrics — DER scoring is
not wired in.

> Uses `pyannote/speaker-diarization@2.1` (older pipeline). The
> `transcriber/diarize.py` in the local CLI uses `3.1`. See root README
> issue #7 — pick one.

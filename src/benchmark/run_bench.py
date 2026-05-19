#!/usr/bin/env python3
"""
run_bench.py — One-recording ASR benchmark runner (rec_id only), batched segments.

Designed for AWS batch jobs:
-Each job runs this script for ONE rec_id + ONE model
- Script downloads audio + XML from S3 using prefixes + rec_id
- Parses XML, extracts segment audio, runs inference in batches
- Computes metrics (global WER/CER + WMER-bucket breakdown + runtime/RTF + peak VRAM)
- Uploads a single metrics.json to S3

Docker images:
- Use one image per model-family (whisper / omnilingual / qwen) to avoid dependency conflicts.
- This script uses lazy imports inside build_asr() so missing libs for other models won't crash.

Requirements inside your Docker image:
- ffmpeg installed (used to slice audio quickly)
- python deps:
    pip install boto3 torch jiwer soundfile
- plus model deps per image:
    whisper: transformers
    omnilingual: omnilingual-asr
    qwen: qwen_asr

Example:
python run_bench.py \
  --model whisper-small \
  --rec_id 0010E262-0FE5-4E70-A9F6-1DBA282726C9 \
  --bucket s3-qasr-dataset \
  --audio_prefix qasr/processed/audio/ \
  --xml_prefix qasr/processed/transcript/ \
  --metrics_out_prefix s3://s3-qasr-dataset/qasr/benchmarks/run=001/model=whisper-small/ \
  --device cuda \
  --precision fp16 \
  --batch_size 8
"""

import argparse
import json
import logging
import math
import os
import sys
import re
import shutil
import subprocess
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import xml.etree.ElementTree as ET

import boto3
from botocore.config import Config

import torch
from jiwer import wer, cer
import soundfile as sf

# -----------------------------
# Constants
# -----------------------------
SAMPLE_RATE = 16000  # Hz — used everywhere audio is sliced or read

# -----------------------------
# Logging
# -----------------------------
logging.basicConfig(
    level=logging.INFO,  
    format="%(asctime)s %(levelname)s %(name)s — %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%SZ",
    stream=sys.stdout,         
)
log = logging.getLogger(__name__)

# -----------------------------
# Utilities
# -----------------------------
_S3_URI_RE = re.compile(r"^s3://([^/]+)/(.+)$")

def is_s3_uri(x: str) -> bool:
    return _S3_URI_RE.match(x) is not None

def parse_s3_uri(uri: str) -> Tuple[str, str]:
    m = _S3_URI_RE.match(uri)
    if not m:
        raise ValueError(f"Not an s3:// URI: {uri}")
    return m.group(1), m.group(2)

# boto3 client with built-in exponential-backoff retry
_S3_CONFIG = Config(retries={"max_attempts": 5, "mode": "adaptive"})

def make_s3_client():
    return boto3.client("s3", config=_S3_CONFIG)

def s3_download_key(s3, bucket: str, key: str, local_path: Path) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    log.info("S3 download: s3://%s/%s -> %s", bucket, key, local_path)
    s3.download_file(bucket, key, str(local_path))

def s3_upload_file(s3, local_path: Path, s3_uri: str) -> None:
    bucket, key = parse_s3_uri(s3_uri)
    log.info("S3 upload: %s -> s3://%s/%s", local_path, bucket, key)
    s3.upload_file(str(local_path), bucket, key)

def safe_float(x: Optional[str]) -> Optional[float]:
    if x is None:
        return None
    try:
        v = float(x)
        return None if math.isnan(v) or math.isinf(v) else v
    except Exception:
        return None

def normalize_ext(ext: str) -> str:
    return ext if ext.startswith(".") else f".{ext}"


# -----------------------------
# Arabic text normalisation
# -----------------------------
# Alef variants → bare Alef
_ALEF_RE = re.compile(r"[أإآٱ]")
# Teh Marbuta → Heh
_TEH_MARBUTA_RE = re.compile(r"ة")
# Arabic diacritics (tashkeel) Unicode block U+064B–U+065F and tatweel U+0640
_DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0640]")
# Collapse multiple spaces
_MULTI_SPACE_RE = re.compile(r"\s+")

def normalize_arabic(text: str) -> str:
    """
    Standard Arabic ASR normalisation applied to both ref and hyp before scoring.
    Steps:
      1. Unicode NFC
      2. Strip diacritics / tashkeel
      3. Remove tatweel (kashida)
      4. Normalise Alef variants → ا
      5. Normalise Teh Marbuta → ه
      6. Strip leading/trailing whitespace, collapse internal spaces
    """
    text = unicodedata.normalize("NFC", text)
    text = _DIACRITICS_RE.sub("", text)          # removes tatweel too (U+0640 is in range)
    text = _ALEF_RE.sub("ا", text)
    text = _TEH_MARBUTA_RE.sub("ه", text)
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


# -----------------------------
# XML parsing (QASR)
# -----------------------------
AR_PUNCT = set([",", ".", ":", ";", "،", "؛", "؟", "!", "…", "(", ")", "[", "]", "{", "}", "«", "»"])
# Note: tatweel (ـ) removed from punct set — it is handled by normalize_arabic as a diacritic.

def join_ar_tokens(tokens: List[str]) -> str:
    """
    XML has punctuation as tokens. Attach punctuation to previous token.
    Leading punctuation (no prior token) is preserved as its own token rather
    than silently dropped.
    """
    out: List[str] = []
    for t in tokens:
        t = (t or "").strip()
        if not t:
            continue
        if out and (t in AR_PUNCT):
            # attach to previous word
            out[-1] = out[-1] + t
        else:
            out.append(t)
    return " ".join(out).strip()

@dataclass
class Segment:
    seg_id: str
    start: float  # start time (s)
    end: float    # end time (s)
    awd: Optional[float]  # average word duration
    pmer: Optional[float]
    wmer: Optional[float]  # drift metric (from dataset provider alignment)
    ref: str  # reference transcript (words inside <element type="word">)

def parse_qasr_xml(xml_path: Path, annotation_id: str = "transcript_align") -> List[Segment]:
    tree = ET.parse(str(xml_path))
    root = tree.getroot()

    seg_parent = root.find(f".//body/segments[@annotation_id='{annotation_id}']")
    if seg_parent is None:
        log.warning(
            "annotation_id='%s' not found in XML; falling back to first <segments> element. "
            "Verify this is the correct annotation layer.",
            annotation_id,
        )
        seg_parent = root.find(".//body/segments")
    if seg_parent is None:
        raise ValueError("No <segments> found in XML")

    segments: List[Segment] = []
    for seg in seg_parent.findall(".//segment"):
        st = float(seg.attrib["starttime"])
        et = float(seg.attrib["endtime"])
        seg_id = seg.attrib.get("id", f"seg_{st}_{et}")

        awd = safe_float(seg.attrib.get("AWD"))
        pmer = safe_float(seg.attrib.get("PMER"))
        wmer = safe_float(seg.attrib.get("WMER"))

        toks: List[str] = []
        for el in seg.findall(".//element"):
            if el.attrib.get("type") == "word" and el.text is not None:
                toks.append(el.text)
        ref = join_ar_tokens(toks)

        segments.append(Segment(
            seg_id=seg_id,
            start=st,
            end=et,
            awd=awd,
            pmer=pmer,
            wmer=wmer,
            ref=ref,
        ))

    return segments


# -----------------------------
# Audio slicing (ffmpeg)
# -----------------------------
def extract_wav_segment_ffmpeg(
    src_audio: Path,
    dst_wav: Path,
    start_s: float,
    end_s: float,
    sample_rate: int = SAMPLE_RATE,
) -> float:
    """
    Extracts [start_s, end_s] from src_audio to a mono 16k wav file.
    Returns duration used (seconds).
    Raises ValueError for inverted timestamps; raises subprocess.CalledProcessError on ffmpeg failure.
    """
    if end_s <= start_s:
        raise ValueError(f"Inverted/zero-length segment: start={start_s} end={end_s}")

    dur = end_s - start_s
    dst_wav.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-ss", f"{start_s:.3f}",
        "-t", f"{dur:.3f}",
        "-i", str(src_audio),
        "-ac", "1",
        "-ar", str(sample_rate),
        "-f", "wav",
        str(dst_wav),
        "-y",
    ]
    subprocess.run(cmd, check=True)
    return dur


# -----------------------------
# Model wrappers (batched)
# -----------------------------
class BaseASR:
    def transcribe_batch(self, wav_paths: List[str]) -> List[str]:
        raise NotImplementedError

def build_asr(model_name: str, device: str, precision: str, batch_size: int) -> BaseASR:
    device = device.lower()
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    prec = precision.lower()
    if prec == "fp16":
        dtype = torch.float16
    elif prec in ("bf16", "bfloat16"):
        dtype = torch.bfloat16
    else:
        dtype = torch.float32

    # --- Omnilingual-ASR ---
    if model_name in ("omniASR_CTC_300M", "omniASR_CTC_1B", "omniASR_LLM_300M", "omniASR_LLM_1B"):
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        if model_name in ("omniASR_CTC_300M", "omniASR_CTC_1B"):
            card = "omniASR_CTC_300M_v2" if model_name.endswith("300M") else "omniASR_CTC_1B_v2"
            pipe = ASRInferencePipeline(model_card=card, device="cuda" if use_cuda else "cpu")

            class OmniCTC(BaseASR):
                def transcribe_batch(self, wav_paths: List[str]) -> List[str]:
                    results = pipe.transcribe(wav_paths, batch_size=min(batch_size, len(wav_paths)))
                    return [t.strip() for t in results]

            return OmniCTC()

        else:
            card = "omniASR_LLM_300M_v2" if model_name.endswith("300M") else "omniASR_LLM_1B_v2"
            pipe = ASRInferencePipeline(model_card=card, device="cuda" if use_cuda else "cpu")
            lang_code = os.getenv("OMNI_LANG_CODE", "arb_Arab")

            class OmniLLM(BaseASR):
                def transcribe_batch(self, wav_paths: List[str]) -> List[str]:
                    langs = [lang_code] * len(wav_paths)
                    results = pipe.transcribe(wav_paths, lang=langs, batch_size=min(batch_size, len(wav_paths)))
                    return [t.strip() for t in results]

            return OmniLLM()

    # --- Whisper ---
    if model_name in ("whisper-small", "whisper-medium", "whisper-large-v2"):
        from transformers import WhisperProcessor, WhisperForConditionalGeneration

        hf_id = {
            "whisper-small": "openai/whisper-small",
            "whisper-medium": "openai/whisper-medium",
            "whisper-large-v2": "openai/whisper-large-v2",
        }[model_name]

        processor = WhisperProcessor.from_pretrained(hf_id)
        model = WhisperForConditionalGeneration.from_pretrained(hf_id)

        if use_cuda:
            model = model.to("cuda")
            if dtype in (torch.float16, torch.bfloat16):
                model = model.to(dtype=dtype)

        force_ar = os.getenv("WHISPER_FORCE_AR", "1") == "1"
        forced_ids = processor.get_decoder_prompt_ids(language="arabic", task="transcribe") if force_ar else None

        class WhisperASR(BaseASR):
            def transcribe_batch(self, wav_paths: List[str]) -> List[str]:
                audios = []
                for p in wav_paths:
                    audio, sr = sf.read(p)
                    # Segments are always sliced as 16k mono wav; guard for safety
                    if sr != SAMPLE_RATE:
                        raise ValueError(f"Unexpected sample rate {sr} in {p}; expected {SAMPLE_RATE}")
                    audios.append(audio)

                inputs = processor(
                    audios,
                    sampling_rate=SAMPLE_RATE,
                    return_tensors="pt",
                    padding="max_length",
                    # Truncate to Whisper's 30s window rather than padding beyond it;
                    # short segments still get padded to 30s — this is a Whisper limitation.
                    truncation=True,
                )

                feats = inputs.input_features
                if use_cuda:
                    feats = feats.to("cuda")

                gen_kwargs = {}
                if forced_ids is not None:
                    gen_kwargs["forced_decoder_ids"] = forced_ids

                gen = model.generate(feats, **gen_kwargs)
                texts = processor.batch_decode(gen, skip_special_tokens=True)
                return [t.strip() for t in texts]

        return WhisperASR()

    # --- Qwen3-ASR ---
    if model_name in ("Qwen3-ASR-0.6B", "Qwen3-ASR-1.7B"):
        from qwen_asr import Qwen3ASRModel

        hf_id = "Qwen/Qwen3-ASR-0.6B" if "0.6B" in model_name else "Qwen/Qwen3-ASR-1.7B"
        qwen = Qwen3ASRModel.from_pretrained(
            hf_id,
            dtype=dtype,
            device_map="cuda:0" if use_cuda else "cpu",
            max_inference_batch_size=max(1, min(batch_size, 32)),
            max_new_tokens=256,
        )

        class QwenASR(BaseASR):
            def transcribe_batch(self, wav_paths: List[str]) -> List[str]:
                results = qwen.transcribe(
                    audio=wav_paths,
                    language=["Arabic"] * len(wav_paths),
                )
                return [r.text.strip() for r in results]

        return QwenASR()

    raise ValueError(f"Unsupported model: {model_name}")


# -----------------------------
# Metrics
# -----------------------------
def bucket_wmer(w: Optional[float]) -> str:
    if w is None:
        return "unknown"
    if w <= 5:  return "0-5"
    if w <= 10: return "5-10"
    if w <= 20: return "10-20"
    if w <= 30: return "20-30"
    return "30+"

def _length_weighted_wer(refs: List[str], hyps: List[str]) -> Optional[float]:
    """
    Compute WER as total_edit_distance / total_ref_words (length-weighted).
    This is equivalent to, but more correct than, concatenating all text,
    because it avoids spurious edit-distance errors at segment join boundaries.
    """
    from jiwer import process_words
    total_hits = total_substitutions = total_deletions = total_insertions = 0
    total_ref_words = 0
    for r, h in zip(refs, hyps):
        if not r:
            continue
        out = process_words(r, h)
        total_hits          += out.hits
        total_substitutions += out.substitutions
        total_deletions     += out.deletions
        total_insertions    += out.insertions
        total_ref_words     += len(r.split())

    if total_ref_words == 0:
        return None
    return (total_substitutions + total_deletions + total_insertions) / total_ref_words

def _length_weighted_cer(refs: List[str], hyps: List[str]) -> Optional[float]:
    """Same idea as _length_weighted_wer but at character level."""
    from jiwer import process_characters
    total_substitutions = total_deletions = total_insertions = 0
    total_ref_chars = 0
    for r, h in zip(refs, hyps):
        if not r:
            continue
        out = process_characters(r, h)
        total_substitutions += out.substitutions
        total_deletions     += out.deletions
        total_insertions    += out.insertions
        total_ref_chars     += len(r.replace(" ", ""))

    if total_ref_chars == 0:
        return None
    return (total_substitutions + total_deletions + total_insertions) / total_ref_chars

def compute_metrics_segment_level(rows: List[Dict]) -> Dict:
    """
    rows: per-segment dicts containing: ref, hyp, dur, WMER
    Computes:
      - global_wer / global_cer: length-weighted WER/CER across all segments
      - avg_segment_wer / avg_segment_cer: simple mean of per-segment WER/CER (diagnostic)
      - by_wmer_bucket: same metrics restricted to segments per WMER bucket

    All text is Arabic-normalised before scoring.
    """
    rows = [r for r in rows if (r.get("ref") is not None and r.get("ref") != "")]

    # Normalise ref and hyp before any metric computation
    refs = [normalize_arabic(r["ref"]) for r in rows]
    hyps = [normalize_arabic(r.get("hyp") or "") for r in rows]

    global_wer_val = _length_weighted_wer(refs, hyps)
    global_cer_val = _length_weighted_cer(refs, hyps)

    seg_wers = [wer(r, h) for r, h in zip(refs, hyps) if r] if refs else []
    seg_cers = [cer(r, h) for r, h in zip(refs, hyps) if r] if refs else []

    avg_seg_wer = (sum(seg_wers) / len(seg_wers)) if seg_wers else None
    avg_seg_cer = (sum(seg_cers) / len(seg_cers)) if seg_cers else None

    # WMER bucket breakdown
    by_bucket: Dict[str, Dict] = {}
    buckets: Dict[str, List[int]] = {}
    for i, row in enumerate(rows):
        b = bucket_wmer(row.get("WMER"))
        buckets.setdefault(b, []).append(i)

    for b, idxs in buckets.items():
        b_refs = [refs[i] for i in idxs]
        b_hyps = [hyps[i] for i in idxs]

        b_seg_wers = [wer(r, h) for r, h in zip(b_refs, b_hyps) if r]
        b_seg_cers = [cer(r, h) for r, h in zip(b_refs, b_hyps) if r]

        by_bucket[b] = {
            "n_segments": len(idxs),
            "global_wer": _length_weighted_wer(b_refs, b_hyps),
            "global_cer": _length_weighted_cer(b_refs, b_hyps),
            "avg_segment_wer": (sum(b_seg_wers) / len(b_seg_wers)) if b_seg_wers else None,
            "avg_segment_cer": (sum(b_seg_cers) / len(b_seg_cers)) if b_seg_cers else None,
        }

    total_audio_s = float(sum(r.get("dur", 0.0) for r in rows))
    return {
        "n_segments": len(rows),
        "total_audio_s": total_audio_s,
        "global_wer": global_wer_val,
        "global_cer": global_cer_val,
        "avg_segment_wer": avg_seg_wer,
        "avg_segment_cer": avg_seg_cer,
        "by_wmer_bucket": by_bucket,
    }

def rows_from_batch(
    hyps: Optional[List[str]],
    batch_meta: List[Segment],
    used_durs: List[float],
    error_msg: Optional[str] = None,
) -> List[Dict]:
    if hyps is not None and len(hyps) != len(batch_meta):
        # Log a clear warning and mark all affected segments
        log.warning(
            "Hypothesis count mismatch: expected %d, got %d. "
            "Affected segments will be marked with an error.",
            len(batch_meta), len(hyps),
        )
        error_msg = error_msg or f"hyp_count_mismatch: expected {len(batch_meta)} got {len(hyps)}"
        hyps = None  # fall through to empty-hyp path so no silent metric corruption

    rows: List[Dict] = []
    for i, seg in enumerate(batch_meta):
        hyp = hyps[i] if (hyps is not None) else ""
        rows.append({
            "seg_id": seg.seg_id,
            "start": seg.start,
            "end": seg.end,
            "dur": float(used_durs[i]),
            "ref": seg.ref,
            "hyp": hyp,
            "AWD": seg.awd,
            "PMER": seg.pmer,
            "WMER": seg.wmer,
            "error": error_msg,
        })
    return rows


# -----------------------------
# Batch WAV cleanup helper
# -----------------------------
def cleanup_batch_wavs(wav_paths: List[str]) -> None:
    """Delete temporary segment WAV files after each batch to avoid disk accumulation."""
    for p in wav_paths:
        try:
            Path(p).unlink(missing_ok=True)
        except Exception as e:
            log.warning("Failed to delete temp WAV %s: %s", p, e)


# -----------------------------
# Main: one recording
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Run ASR benchmark for one recording id (rec_id)")
    parser.add_argument("--model", type=str, required=True,
                        help="omniASR_CTC_300M | omniASR_LLM_300M | whisper-small | whisper-medium | Qwen3-ASR-0.6B | ...")
    parser.add_argument("--rec_id", type=str, required=True,
                        help="Recording id, e.g. 0010E262-0FE5-4E70-A9F6-1DBA282726C9")

    parser.add_argument("--bucket", type=str, required=True, help="S3 bucket name holding audio+xml")
    parser.add_argument("--audio_prefix", type=str, required=True,
                        help="S3 prefix for audio files, e.g. qasr/processed/audio/")
    parser.add_argument("--xml_prefix", type=str, required=True,
                        help="S3 prefix for xml files, e.g. qasr/processed/transcript/")

    parser.add_argument("--audio_ext", type=str, default=".wav",
                        help="Audio extension: wav/mp3/... (with or without dot)")
    parser.add_argument("--xml_ext", type=str, default=".xml",
                        help="XML extension (with or without dot)")
    parser.add_argument("--metrics_out_prefix", type=str, required=True,
                        help="S3 prefix (s3://...) where metrics are written, "
                             "e.g. s3://bucket/bench/run=001/model=whisper-small/")

    parser.add_argument("--device", type=str, default="cuda", help="cuda or cpu")
    parser.add_argument("--precision", type=str, default="fp16", help="fp16|bf16|fp32")
    parser.add_argument("--workdir", type=str, default="/tmp/bench_work",
                        help="local working directory")
    parser.add_argument("--min_seg_s", type=float, default=1.0,
                        help="skip segments shorter than this (seconds)")
    parser.add_argument("--batch_size", type=int, default=8,
                        help="batch size for inference (segments per forward pass)")
    parser.add_argument("--skip_if_exists", action="store_true",
                        help="If the output metrics file already exists in S3, skip this recording "
                             "(useful for Step Functions retries)")
    args = parser.parse_args()

    if not is_s3_uri(args.metrics_out_prefix):
        raise ValueError("--metrics_out_prefix must be an s3://... URI (a prefix ending with /)")

    s3 = make_s3_client()

    # --- Idempotency: skip if already done (supports Step Functions retries) ---
    out_uri = args.metrics_out_prefix.rstrip("/") + f"/rec={args.rec_id}.metrics.json"
    out_uri_rows = args.metrics_out_prefix.rstrip("/") + f"/rec={args.rec_id}.rows.json"
    if args.skip_if_exists:
        out_bucket, out_key = parse_s3_uri(out_uri)
        try:
            s3.head_object(Bucket=out_bucket, Key=out_key)
            log.info("Output already exists at %s; skipping (--skip_if_exists).", out_uri)
            return
        except s3.exceptions.ClientError:
            pass  # does not exist yet — proceed normally

    # --- Build model BEFORE resetting VRAM stats so peak includes model weights ---
    log.info("Loading model: %s (device=%s precision=%s)", args.model, args.device, args.precision)
    use_cuda = args.device.lower().startswith("cuda") and torch.cuda.is_available()

    # Reset stats BEFORE model load so peak_vram_mb covers both weights + activations
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()

    asr = build_asr(args.model, args.device, args.precision, args.batch_size)

    workdir = Path(args.workdir) / args.model / args.rec_id
    # Only wipe the seg subdir (not downloaded audio/xml) to support partial retry
    seg_dir = workdir / "segs"
    if seg_dir.exists():
        shutil.rmtree(seg_dir)
    seg_dir.mkdir(parents=True, exist_ok=True)

    audio_ext = normalize_ext(args.audio_ext)
    xml_ext = normalize_ext(args.xml_ext)

    local_audio = workdir / f"audio{audio_ext}"
    local_xml = workdir / f"transcript{xml_ext}"

    audio_key = f"{args.audio_prefix.rstrip('/')}/{args.rec_id}{audio_ext}"
    xml_key = f"{args.xml_prefix.rstrip('/')}/{args.rec_id}{xml_ext}"

    # Download (skip if already present from a previous attempt)
    if not local_audio.exists():
        s3_download_key(s3, args.bucket, audio_key, local_audio)
    else:
        log.info("Reusing cached audio: %s", local_audio)

    if not local_xml.exists():
        s3_download_key(s3, args.bucket, xml_key, local_xml)
    else:
        log.info("Reusing cached xml: %s", local_xml)

    # Parse XML segments
    segments = parse_qasr_xml(local_xml)
    log.info("Parsed %d segments from XML", len(segments))

    t0 = time.time()

    batch_wavs: List[str] = []
    batch_meta: List[Segment] = []
    used_durs: List[float] = []
    rows: List[Dict] = []

    for i, seg in enumerate(segments):
        dur = seg.end - seg.start

        # Detect and reject malformed timestamps
        if dur <= 0:
            log.warning(
                "Segment %s has inverted/zero timestamps (start=%.3f end=%.3f); skipping.",
                seg.seg_id, seg.start, seg.end,
            )
            rows.append({
                "seg_id": seg.seg_id,
                "start": seg.start,
                "end": seg.end,
                "dur": float(dur),
                "ref": seg.ref,
                "hyp": "",
                "AWD": seg.awd,
                "PMER": seg.pmer,
                "WMER": seg.wmer,
                "error": f"invalid_timestamps: start={seg.start} end={seg.end}",
            })
            continue

        if dur < args.min_seg_s:
            continue
        if not seg.ref:
            continue

        seg_wav = seg_dir / f"{i:06d}.wav"
        try:
            used_dur = extract_wav_segment_ffmpeg(
                local_audio, seg_wav, seg.start, seg.end, sample_rate=SAMPLE_RATE
            )
        except Exception as e:
            log.error("ffmpeg failed for segment %s: %s", seg.seg_id, e)
            rows.append({
                "seg_id": seg.seg_id,
                "start": seg.start,
                "end": seg.end,
                "dur": float(dur),
                "ref": seg.ref,
                "hyp": "",
                "AWD": seg.awd,
                "PMER": seg.pmer,
                "WMER": seg.wmer,
                "error": f"ffmpeg_extract_failed: {e}",
            })
            continue

        batch_wavs.append(str(seg_wav))
        batch_meta.append(seg)
        used_durs.append(float(used_dur))

        if len(batch_wavs) >= args.batch_size:
            try:
                hyps = asr.transcribe_batch(batch_wavs)
                rows.extend(rows_from_batch(hyps, batch_meta, used_durs))
            except Exception as e:
                log.error("Inference failed for batch ending at segment %s: %s", seg.seg_id, e)
                rows.extend(rows_from_batch(None, batch_meta, used_durs,
                                            error_msg=f"inference_failed: {e}"))
            finally:
                # Always clean up WAVs, even on inference failure
                cleanup_batch_wavs(batch_wavs)
            batch_wavs, batch_meta, used_durs = [], [], []

    # Flush remaining segments
    if batch_wavs:
        try:
            hyps = asr.transcribe_batch(batch_wavs)
            rows.extend(rows_from_batch(hyps, batch_meta, used_durs))
        except Exception as e:
            log.error("Inference failed for final batch: %s", e)
            rows.extend(rows_from_batch(None, batch_meta, used_durs,
                                        error_msg=f"inference_failed: {e}"))
        finally:
            cleanup_batch_wavs(batch_wavs)

    wall_s = time.time() - t0

    peak_vram_mb = None
    if use_cuda:
        peak_vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)

    # Compute metrics
    metrics = compute_metrics_segment_level(rows)
    metrics.update({
        "rec_id": args.rec_id,
        "model": args.model,
        "device": args.device,
        "precision": args.precision,
        "runtime_s": wall_s,
        "rtf": (wall_s / metrics["total_audio_s"]) if metrics["total_audio_s"] > 0 else None,
        "peak_vram_mb": peak_vram_mb,
        "audio_key": audio_key,
        "xml_key": xml_key,
        "n_segments_total_in_xml": len(segments),
        "n_segments_used": metrics["n_segments"],
        # Run provenance
        "run_timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "script_version": os.getenv("BENCH_SCRIPT_VERSION", "unknown"),
    })

    # Write local metrics
    out_local = workdir / "metrics.json"
    with open(out_local, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    out_rows = workdir / "rows.json"
    with open(out_rows, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=2)

    # Upload to S3
    log.info("Uploading metrics -> %s", out_uri)
    s3_upload_file(s3, out_local, out_uri)
    log.info("Uploading rows -> %s", out_uri_rows)
    s3_upload_file(s3, out_rows, out_uri_rows)

    # Cleanup temp segment dir (audio + xml kept in case of retry)
    shutil.rmtree(seg_dir, ignore_errors=True)
    log.info("Done. wall_time=%.1fs RTF=%s", wall_s, metrics.get("rtf"))


if __name__ == "__main__":
    main()
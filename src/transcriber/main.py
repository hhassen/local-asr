"""
main.py — entry point for the transcription pipeline

Usage:
    python main.py <audio_file> [options]

Options:
    --model MODEL_ID      HuggingFace model ID (default: Qwen/Qwen3-ASR-0.6B)
    --device DEVICE       cuda | mps | cpu  (default: auto-detect)
    --language LANG       Force a language. For Qwen: "English", "French" etc.
    --diarize             Enable speaker diarization (requires HF_TOKEN env var
                          and pyannote.audio installed)
    --num-speakers N      Exact number of speakers (optional, improves diarization)
    --min-speakers N      Minimum speakers hint (optional)
    --max-speakers N      Maximum speakers hint (optional)
    --keep-checkpoint     Keep checkpoint files after a successful run.

Examples:
    python main.py interview.mp3
    python main.py podcast.mp3 --diarize
    python main.py debate.mp3 --diarize --num-speakers 2
    python main.py long.mp3 --model Qwen/Qwen3-ASR-1.7B --device cuda

Pause at any time with Ctrl+C. Re-run the same command to resume.
"""

import argparse
import json
import sys
from pathlib import Path

from transcriber.audio import (
    decode_audio,
    segment_audio,
    segment_audio_diarized,
    duration_seconds,
    FULL_CONTEXT_MAX_SEC,
)
from transcriber.model import load_model
from transcriber.stitch import apply_offset
from transcriber.state import CheckpointStore
from transcriber.output import IncrementalWriter, jsonl_to_json

DEFAULT_MODEL = "Qwen/Qwen3-ASR-0.6B"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_existing_jsonl(audio_path: str) -> list[dict]:
    """
    Load already-written ASR segments from <audio>.jsonl.

    Useful when resuming from checkpoint: we need the full transcript,
    including previous chunks, to build <audio>.speaker.json at the end.
    """
    jsonl_path = Path(audio_path).with_suffix(".jsonl")

    if not jsonl_path.exists():
        return []

    rows = []

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            rows.append(json.loads(line))

    return rows


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def transcribe(
    audio_path: str,
    model_id: str,
    device: str | None = None,
    forced_language: str | None = None,
    keep_checkpoint: bool = False,
    diarize: bool = False,
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
):
    cp = CheckpointStore(audio_path)
    writer = IncrementalWriter(audio_path, start_index=cp.srt_index)

    language = forced_language or cp.language

    # Important for speaker.json, especially after resume.
    all_segments: list[dict] = _load_existing_jsonl(audio_path)

    model, model_type = load_model(model_id, device)

    if model_type == "qwen":
        from transcriber.infer_qwen import infer_qwen

        def infer(pcm, lang):
            return infer_qwen(pcm, model, forced_language=lang)

    elif model_type == "omniasr":
        from transcriber.infer_omniasr import infer_omniasr

        def infer(pcm, lang):
            return infer_omniasr(pcm, model, forced_language=lang)

    else:
        raise ValueError(f"Unknown model_type: {model_type}")

    print("[pipeline] decoding audio ...")
    audio = decode_audio(audio_path)
    duration = duration_seconds(audio)

    turns = None

    # ── choose segmentation mode ──────────────────────────────────────────────
    if diarize:
        from transcriber.diarize import diarize as run_diarize

        turns = run_diarize(
            audio_path=audio_path,
            audio=audio,
            device=device or "cpu",
            num_speakers=num_speakers,
            min_speakers=min_speakers,
            max_speakers=max_speakers,
        )

        segments_iter = segment_audio_diarized(
            audio,
            turns,
            start_index=cp.resume_chunk,
        )

        mode = f"diarized ({len(set(t['speaker'] for t in turns))} speakers)"

    else:
        segments_iter = segment_audio(audio, start_index=cp.resume_chunk)
        mode = "full-context" if duration <= FULL_CONTEXT_MAX_SEC else "segmented"

    print(
        f"[pipeline] duration: {duration:.1f}s  |  mode: {mode}  |  "
        f"resume from segment {cp.resume_chunk}"
    )

    try:
        for seg_idx, start_sample, pcm, speaker, turn_id in segments_iter:
            if cp.is_done(seg_idx):
                continue

            seg_start_sec = start_sample / 16_000
            seg_duration = len(pcm) / 16_000
            speaker_label = f"  [{speaker}]" if speaker else ""

            print(
                f"  seg {seg_idx:>4}  [{seg_start_sec:7.1f}s  +{seg_duration:.1f}s]"
                f"{speaker_label}  ... ",
                end="",
                flush=True,
            )

            segments, detected_lang = infer(pcm, language)

            if language is None and detected_lang:
                language = detected_lang
                print(f"lang={language}  ", end="", flush=True)

            # Shift timestamps from segment-relative -> absolute file position
            apply_offset(segments, start_sample)

            # Attach speaker metadata to every ASR segment
            for seg in segments:
                seg["speaker"] = speaker
                seg["turn_id"] = turn_id

            writer.append_chunk(segments, language)

            # Keep an in-memory copy so we can build speaker.json at the end.
            all_segments.extend(segments)

            cp.mark_done(seg_idx, language, writer.index)

            end_ts = segments[-1]["end"] if segments else seg_start_sec
            print(f"{len(segments):>4} segments  (file pos {end_ts:.1f}s)")

    except KeyboardInterrupt:
        print("\n\n[pipeline] interrupted — partial output is saved.")
        print(f"  Re-run the same command to resume from segment {cp.resume_chunk}.")
        sys.exit(0)

    # ── final exports ─────────────────────────────────────────────────────────
    json_path = jsonl_to_json(str(Path(audio_path).with_suffix(".jsonl")))

    speaker_json_path = None

    if diarize and turns is not None:
        from transcriber.speaker_merge import (
            merge_asr_with_diarization,
            save_speaker_json,
        )

        speaker_turns = merge_asr_with_diarization(
            segments=all_segments,
            diarization_turns=turns,
        )

        speaker_json_path = save_speaker_json(audio_path, speaker_turns)

    print("\n[pipeline] complete.")
    print(f"  language : {language}")
    print(f"  segments : {writer.index - 1}")
    print("  outputs  :")

    for ext in (".srt", ".vtt", ".txt", ".jsonl", ".json", ".speaker.json"):
        p = Path(audio_path).with_suffix(ext)

        if p.exists():
            print(f"    {p}")

    if speaker_json_path:
        print(f"  speaker UI input: {speaker_json_path}")

    if not keep_checkpoint:
        cp.delete()

        if diarize:
            from transcriber.diarize import delete_cache

            delete_cache(audio_path)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Offline transcription pipeline (Qwen3-ASR / omniASR-CTC)"
    )

    parser.add_argument("audio", help="Path to audio file (MP3, AAC, WAV, ...)")

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"HuggingFace model ID (default: {DEFAULT_MODEL})",
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Force device: cuda | mps | cpu  (default: auto-detect)",
    )

    parser.add_argument(
        "--language",
        default=None,
        help="Force a language: 'English', 'French', 'Arabic' etc.",
    )

    parser.add_argument(
        "--diarize",
        action="store_true",
        help="Enable speaker diarization (requires HF_TOKEN and pyannote.audio)",
    )

    parser.add_argument(
        "--num-speakers",
        type=int,
        default=None,
        help="Exact number of speakers (improves diarization accuracy)",
    )

    parser.add_argument(
        "--min-speakers",
        type=int,
        default=None,
        help="Minimum number of speakers hint",
    )

    parser.add_argument(
        "--max-speakers",
        type=int,
        default=None,
        help="Maximum number of speakers hint",
    )

    parser.add_argument(
        "--keep-checkpoint",
        action="store_true",
        help="Keep checkpoint files after a successful run",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    transcribe(
        audio_path=args.audio,
        model_id=args.model,
        device=args.device,
        forced_language=args.language,
        keep_checkpoint=args.keep_checkpoint,
        diarize=args.diarize,
        num_speakers=args.num_speakers,
        min_speakers=args.min_speakers,
        max_speakers=args.max_speakers,
    )
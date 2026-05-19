"""
speaker_merge.py — merge ASR word/segment timestamps with speaker diarization turns.

Input:
    segments:
        [{"word": "...", "start": 1.23, "end": 1.56}, ...]

    turns:
        [{"speaker": "SPEAKER_00", "start": 0.8, "end": 7.4}, ...]

Output:
    speaker turns:
        [
            {
                "speaker": "SPEAKER_00",
                "turn_id": 0,
                "start": 0.8,
                "end": 7.4,
                "text": "...",
                "words": [...]
            }
        ]
"""

import json
from pathlib import Path


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    """Return overlap duration between two time intervals."""
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _best_speaker_for_segment(
    segment: dict,
    diarization_turns: list[dict],
) -> str | None:
    """
    Assign an ASR segment/word to the speaker turn with maximum time overlap.
    """

    seg_start = float(segment["start"])
    seg_end = float(segment["end"])

    best_speaker = None
    best_overlap = 0.0

    for turn in diarization_turns:
        ov = _overlap(
            seg_start,
            seg_end,
            float(turn["start"]),
            float(turn["end"]),
        )

        if ov > best_overlap:
            best_overlap = ov
            best_speaker = turn["speaker"]

    return best_speaker


def merge_asr_with_diarization(
    segments: list[dict],
    diarization_turns: list[dict],
    max_gap_same_speaker: float = 1.0,
) -> list[dict]:
    """
    Merge ASR timestamped segments with diarization speaker turns.

    Returns speaker-grouped transcript turns.
    """

    if not segments:
        return []

    if not diarization_turns:
        return [
            {
                "speaker": "UNKNOWN",
                "turn_id": 0,
                "start": float(segments[0]["start"]),
                "end": float(segments[-1]["end"]),
                "text": " ".join(s["word"] for s in segments),
                "words": segments,
            }
        ]

    segments = sorted(segments, key=lambda s: float(s["start"]))
    diarization_turns = sorted(diarization_turns, key=lambda t: float(t["start"]))

    assigned = []

    for seg in segments:
        speaker = _best_speaker_for_segment(seg, diarization_turns)

        if speaker is None:
            speaker = "UNKNOWN"

        assigned.append(
            {
                "speaker": speaker,
                "word": seg["word"],
                "start": float(seg["start"]),
                "end": float(seg["end"]),
            }
        )

    speaker_turns = []

    for word in assigned:
        if not speaker_turns:
            speaker_turns.append(
                {
                    "speaker": word["speaker"],
                    "turn_id": 0,
                    "start": word["start"],
                    "end": word["end"],
                    "words": [word],
                }
            )
            continue

        last = speaker_turns[-1]

        same_speaker = last["speaker"] == word["speaker"]
        small_gap = word["start"] - last["end"] <= max_gap_same_speaker

        if same_speaker and small_gap:
            last["words"].append(word)
            last["end"] = word["end"]

        else:
            speaker_turns.append(
                {
                    "speaker": word["speaker"],
                    "turn_id": len(speaker_turns),
                    "start": word["start"],
                    "end": word["end"],
                    "words": [word],
                }
            )

    for i, turn in enumerate(speaker_turns):
        turn["turn_id"] = i
        turn["start"] = round(turn["start"], 3)
        turn["end"] = round(turn["end"], 3)
        turn["text"] = " ".join(w["word"] for w in turn["words"])

        for w in turn["words"]:
            w["start"] = round(w["start"], 3)
            w["end"] = round(w["end"], 3)

    return speaker_turns


def save_speaker_json(audio_path: str, speaker_turns: list[dict]) -> str:
    """
    Save speaker-aware transcript next to the audio file.

    Example:
        test.mp3 -> test.speaker.json
    """

    path = Path(audio_path).with_suffix(".speaker.json")

    path.write_text(
        json.dumps(speaker_turns, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"[output] speaker transcript saved to {path.name}")

    return str(path)
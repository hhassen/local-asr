"""
audio.py — decode MP3/AAC and segment audio at silence boundaries

Three modes (chosen automatically):

  - Full context : audio <= FULL_CONTEXT_MAX_SEC → yields the whole file as
                   a single segment. Best quality; model sees everything at once.

  - Segmented    : audio >  FULL_CONTEXT_MAX_SEC → splits at silence-low points
                   near every TARGET_SEG_SEC seconds (±SEARCH_SEC window).
                   No overlap. No dedup. Clean boundaries.

  - Diarized     : caller passes speaker turns from diarize.py →
                   segment_audio_diarized() cuts at speaker boundaries first,
                   then silence-splits within long turns.

Cut-point logic mirrors antirez/qwen-asr segmented mode (-S 20 -W 3):
  1. Compute per-frame RMS energy in ENERGY_WINDOW_SEC windows.
  2. Around each target cut, scan ±SEARCH_SEC for the lowest-energy frame.
  3. Cut there (sample-aligned to the energy window).
"""

import subprocess
import numpy as np
from pathlib import Path

# ── constants ────────────────────────────────────────────────────────────────
SR                   = 16_000   # sample rate expected by Qwen3-ASR
FULL_CONTEXT_MAX_SEC = 60       # files ≤ this → single full-context pass
TARGET_SEG_SEC       = 20       # ideal segment length when splitting
SEARCH_SEC           = 3        # half-width of silence-search window around cut
MAX_TURN_SEC         = 20       # speaker turns longer than this get silence-split


# ── audio loading ─────────────────────────────────────────────────────────────

def decode_audio(path: str) -> np.ndarray:
    """
    Decode any ffmpeg-supported format to 16 kHz mono float32 PCM.
    No temporary files are written.
    """
    path = str(Path(path).resolve())
    cmd = [
        "ffmpeg", "-i", path,
        "-ar", str(SR),
        "-ac", "1",
        "-f", "f32le",
        "-loglevel", "error",
        "-"
    ]
    result = subprocess.run(cmd, capture_output=True, check=True)
    audio = np.frombuffer(result.stdout, dtype=np.float32)
    if audio.size == 0:
        raise ValueError(f"ffmpeg produced no audio from: {path}")
    return audio


def duration_seconds(audio: np.ndarray) -> float:
    return len(audio) / SR


# ── silence-aware cut-point finder ───────────────────────────────────────────

def _energy_frames(audio: np.ndarray, window_sec: float = 0.1) -> np.ndarray:
    """
    Compute RMS energy in non-overlapping windows of `window_sec` seconds.
    Returns a 1-D array of energy values, one per window.
    """
    win = max(1, int(window_sec * SR))
    n_frames = len(audio) // win
    if n_frames == 0:
        return np.array([np.sqrt(np.mean(audio ** 2))])
    frames = audio[: n_frames * win].reshape(n_frames, win)
    return np.sqrt(np.mean(frames ** 2, axis=1))


def _find_silence_cut(
    audio: np.ndarray,
    target_sample: int,
    search_samples: int,
    energy_window_sec: float = 0.1,
) -> int:
    """
    Find the lowest-energy point within [target - search, target + search].
    Returns a sample index (aligned to energy window boundaries).
    """
    win_samples = max(1, int(energy_window_sec * SR))
    energies    = _energy_frames(audio, energy_window_sec)

    lo_frame = max(0,               (target_sample - search_samples) // win_samples)
    hi_frame = min(len(energies)-1, (target_sample + search_samples) // win_samples)

    if lo_frame >= hi_frame:
        return min(target_sample, len(audio))

    best_frame = lo_frame + int(np.argmin(energies[lo_frame : hi_frame + 1]))
    return best_frame * win_samples


def _silence_cut_points(
    audio: np.ndarray,
    start_sample: int,
    end_sample: int,
    target_sec: float = TARGET_SEG_SEC,
    search_sec: float = SEARCH_SEC,
) -> list[int]:
    """
    Build cut-point sample indices within [start_sample, end_sample],
    targeting every target_sec seconds with ±search_sec silence search.
    Always includes start_sample and end_sample as boundaries.
    """
    target_step   = int(target_sec * SR)
    search_radius = int(search_sec * SR)

    cuts = [start_sample]
    pos  = start_sample + target_step

    while pos < end_sample:
        cut = _find_silence_cut(audio, pos, search_radius)
        cut = max(cuts[-1] + 1, min(cut, end_sample))
        cuts.append(cut)
        pos = cut + target_step

    if cuts[-1] < end_sample:
        cuts.append(end_sample)

    return cuts


# ── public segmentation APIs ──────────────────────────────────────────────────

def segment_audio(audio: np.ndarray, start_index: int = 0):
    """
    Yield (segment_index, start_sample, pcm_array, speaker, turn_id).

    speaker and turn_id are always None in this mode (no diarization).

    For short audio (≤ FULL_CONTEXT_MAX_SEC):
        Yields one item: the entire audio as segment 0.

    For long audio:
        Splits at silence-minimal points near every TARGET_SEG_SEC seconds.
    """
    total_samples = len(audio)
    duration      = total_samples / SR

    # ── full-context mode ────────────────────────────────────────────────────
    if duration <= FULL_CONTEXT_MAX_SEC:
        if start_index == 0:
            yield 0, 0, audio, None, None
        return

    # ── segmented mode ───────────────────────────────────────────────────────
    cut_points = _silence_cut_points(audio, 0, total_samples)

    for seg_idx in range(len(cut_points) - 1):
        if seg_idx < start_index:
            continue
        start = cut_points[seg_idx]
        end   = cut_points[seg_idx + 1]
        yield seg_idx, start, audio[start:end], None, None


def segment_audio_diarized(
    audio:       np.ndarray,
    turns:       list[dict],
    start_index: int = 0,
):
    """
    Yield (segment_index, start_sample, pcm_array, speaker, turn_id).

    Cuts at speaker turn boundaries (primary) then silence-splits any turn
    longer than MAX_TURN_SEC (secondary). Short turns are a single segment.

    Args:
        audio        : full decoded audio array
        turns        : output of diarize.diarize() — list of speaker turn dicts
        start_index  : resume from this segment index (checkpoint)
    """
    seg_idx = 0

    for turn in turns:
        speaker  = turn["speaker"]
        turn_id  = turn["turn_id"]
        t_start  = int(turn["start"] * SR)
        t_end    = min(int(turn["end"] * SR), len(audio))
        duration = (t_end - t_start) / SR

        if duration <= MAX_TURN_SEC:
            # Short turn — single segment
            if seg_idx >= start_index:
                yield seg_idx, t_start, audio[t_start:t_end], speaker, turn_id
            seg_idx += 1
        else:
            # Long turn — silence-split within turn boundary
            cuts = _silence_cut_points(audio, t_start, t_end)
            for i in range(len(cuts) - 1):
                if seg_idx >= start_index:
                    s = cuts[i]
                    e = cuts[i + 1]
                    yield seg_idx, s, audio[s:e], speaker, turn_id
                seg_idx += 1
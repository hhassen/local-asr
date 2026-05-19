"""
stitch.py — timestamp utilities for silence-segmented transcription

With silence-aware cuts there is no overlap between segments, so there
is nothing to deduplicate.  This module now only contains apply_offset,
which converts chunk-relative timestamps to absolute file positions.

The old dedup_overlap function has been removed — if you need it for
any other pipeline, retrieve it from version control.
"""


def apply_offset(segments: list[dict], start_sample: int, sr: int = 16_000) -> list[dict]:
    """
    Shift segment timestamps from chunk-relative to file-absolute seconds.
    Mutates in place and also returns the list for convenience.

    Args:
        segments     : list of {"word": str, "start": float, "end": float}
        start_sample : first sample of this segment in the full audio array
        sr           : sample rate (default 16 000 Hz)

    Returns:
        The same list with start/end shifted by start_sample / sr.
    """
    offset = start_sample / sr
    for s in segments:
        s["start"] = round(s["start"] + offset, 3)
        s["end"]   = round(s["end"]   + offset, 3)
    return segments
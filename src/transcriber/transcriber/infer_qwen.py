"""
infer_qwen.py — inference for Qwen/Qwen3-ASR-0.6B (and 1.7B)

Uses the official `qwen-asr` package API:
    results = model.transcribe(audio=(pcm, sr), language=None)
    results[0].language  -> "English", "French", etc.
    results[0].text      -> full transcript string

Timestamps require the ForcedAligner to be loaded at model init time
(see model.py). When available, pass return_time_stamps=True and read
results[0].time_stamps instead of building the single-segment fallback.
"""


def infer_qwen(
    pcm,                          # float32 numpy array at 16 kHz
    model,                        # Qwen3ASRModel instance (from model.py)
    forced_language: str | None = None,
) -> tuple[list[dict], str | None]:
    """
    Transcribe one PCM chunk.

    Args:
        pcm              : float32 numpy array at 16 kHz
        model            : Qwen3ASRModel loaded by load_model()
        forced_language  : language name string, e.g. "English" or "French".
                           Pass None on the first chunk (auto-detect), then
                           pass the detected value on all subsequent chunks
                           to improve accuracy and skip detection overhead.

    Returns:
        segments  : list of {"word": str, "start": float, "end": float}
        language  : str | None  e.g. "English"
    """
    results = model.transcribe(
        audio=(pcm, 16_000),     # qwen-asr accepts (np.ndarray, sample_rate)
        language=forced_language, # None = auto-detect
        return_time_stamps=False, # timestamps are not supported for Arabic language/ Change to True if you want to use it for other languages

    )
    r        = results[0]
    language = r.language        # built-in detection, no external library needed

    # --- Timestamps path (only works when ForcedAligner is loaded) ---
    if hasattr(r, "time_stamps") and r.time_stamps:
        segments = []
        for ts in r.time_stamps:
            # ts fields depend on qwen-asr version: text, start_time, end_time
            text = getattr(ts, "text", "").strip()
            if text:
                segments.append({
                    "word":  text,
                    "start": round(float(ts.start_time), 3),
                    "end":   round(float(ts.end_time),   3),
                })
        return segments, language

    # --- Fallback: no aligner loaded, return the full chunk as one segment ---
    # The stitcher will still dedup overlaps correctly based on start time.
    chunk_duration = len(pcm) / 16_000
    segments = [{
        "word":  r.text.strip(),
        "start": 0.0,
        "end":   round(chunk_duration, 3),
    }]
    return segments, language
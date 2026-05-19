"""
infer_omniasr.py — inference for facebook/omniASR-CTC-300M (and mirrors)

Uses the official `omnilingual-asr` package API:
    transcriptions = pipeline.transcribe(audio_files, lang=["eng_Latn"], batch_size=1)

Key differences from Qwen3-ASR:
  - Language must be supplied explicitly as a flores/BCP-47 code like "eng_Latn".
    The CTC model does NOT auto-detect language.
  - Input must be a file path or list of file paths — the pipeline reads the
    file itself via libsndfile. We write a temp WAV for each chunk.
  - Timestamps are NOT natively supported by the CTC pipeline output.
    We return the full chunk as one segment (start=0, end=chunk_duration).
    For word-level timestamps, use the omniASR_LLM variants instead.

Language code format: "{iso639}_{script}"
  English  -> "eng_Latn"
  French   -> "fra_Latn"
  Arabic   -> "ara_Arab"
  Chinese  -> "cmn_Hans"
  See: from omnilingual_asr.models.wav2vec2_llama.lang_ids import supported_langs
"""

import os
import tempfile
import wave
import struct


# Default language when none has been detected yet.
# The omniASR CTC model requires a language — it cannot auto-detect.
# We default to English; you can override via --language on the CLI.
DEFAULT_LANGUAGE = "eng_Latn"


def infer_omniasr(
    pcm,                                    # float32 numpy array at 16 kHz
    model,                                  # ASRInferencePipeline from model.py
    forced_language: str | None = None,
) -> tuple[list[dict], str | None]:
    """
    Transcribe one PCM chunk using the omniASR CTC pipeline.

    Args:
        pcm              : float32 numpy array at 16 kHz
        model            : ASRInferencePipeline loaded by load_model()
        forced_language  : flores/BCP-47 code, e.g. "eng_Latn".
                           Defaults to DEFAULT_LANGUAGE if not provided.

    Returns:
        segments  : list of {"word": str, "start": float, "end": float}
        language  : the language code used (echoed back, not detected)
    """
    lang = forced_language or DEFAULT_LANGUAGE

    # Write PCM to a temporary WAV file — the pipeline reads from disk
    tmp_path = _write_temp_wav(pcm, sample_rate=16_000)
    try:
        transcriptions = model.transcribe(
            [tmp_path],
            lang=[lang],
            batch_size=1,
        )
    finally:
        os.unlink(tmp_path)

    text = transcriptions[0].strip() if transcriptions else ""

    chunk_duration = len(pcm) / 16_000
    segments = [{
        "word":  text,
        "start": 0.0,
        "end":   round(chunk_duration, 3),
    }] if text else []

    return segments, lang


# ---------------------------------------------------------------------------
# Helper: write a minimal PCM WAV without scipy/soundfile dependency
# ---------------------------------------------------------------------------

def _write_temp_wav(pcm, sample_rate: int = 16_000) -> str:
    """Write float32 PCM array to a temp WAV file (16-bit PCM). Returns path."""
    fd, path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)

    # Convert float32 [-1, 1] to int16
    import array
    clipped = [max(-1.0, min(1.0, float(s))) for s in pcm]
    int16   = array.array("h", (int(s * 32767) for s in clipped))

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)          # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())

    return path
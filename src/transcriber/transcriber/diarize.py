"""
diarize.py — speaker diarization using pyannote.audio

Compatible pair:
    pyannote.audio==3.4.0
    pyannote/speaker-diarization-3.1

Requirements:
    pip install pyannote.audio==3.4.0 scipy

You must accept access to:
    https://huggingface.co/pyannote/speaker-diarization-3.1
    https://huggingface.co/pyannote/segmentation-3.0

Set token in PowerShell:
    $env:HF_TOKEN="hf_xxxxx"
"""

import json
import os
import tempfile
import warnings
from pathlib import Path

import numpy as np
import torch
from pyannote.audio import Pipeline

SR = 16_000


# ── cache helpers ─────────────────────────────────────────────────────────────

def _cache_path(audio_path: str) -> Path:
    return Path(audio_path).with_suffix(".diarization.json")


def _load_cache(audio_path: str) -> list[dict] | None:
    p = _cache_path(audio_path)

    if p.exists():
        print(f"[diarize] loading cached diarization from {p.name}")
        return json.loads(p.read_text(encoding="utf-8"))

    return None


def _save_cache(audio_path: str, turns: list[dict]) -> None:
    p = _cache_path(audio_path)
    p.write_text(
        json.dumps(turns, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"[diarize] diarization cached to {p.name}")


def delete_cache(audio_path: str) -> None:
    p = _cache_path(audio_path)

    if p.exists():
        p.unlink()


# ── torch.load patch for PyTorch 2.6+ ─────────────────────────────────────────

def _load_pyannote_pipeline(hf_token: str) -> Pipeline:
    """
    PyTorch 2.6 changed torch.load(weights_only=True) by default.
    pyannote.audio 3.4.0 checkpoints need weights_only=False.

    We patch torch.load temporarily only while loading pyannote.
    """

    original_torch_load = torch.load

    def patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return original_torch_load(*args, **kwargs)

    try:
        torch.load = patched_torch_load

        pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=hf_token,
        )

    finally:
        torch.load = original_torch_load

    if pipeline is None:
        raise RuntimeError(
            "Could not load pyannote pipeline. "
            "Check HF_TOKEN and make sure you accepted access to "
            "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0."
        )

    return pipeline


# ── main diarization ──────────────────────────────────────────────────────────

def diarize(
    audio_path: str,
    audio: np.ndarray,
    device: str = "cpu",
    num_speakers: int | None = None,
    min_speakers: int | None = None,
    max_speakers: int | None = None,
) -> list[dict]:
    """
    Run pyannote diarization on full audio.

    Returns:
        [
            {"speaker": "SPEAKER_00", "turn_id": 0, "start": 0.0, "end": 7.3},
            ...
        ]

    Args:
        audio_path   : original audio path, used as cache key
        audio        : mono float32 numpy array at 16 kHz
        device       : "cuda" or "cpu"
        num_speakers : exact speaker count hint
        min_speakers : minimum speaker count hint
        max_speakers : maximum speaker count hint
    """

    # ── cache check ───────────────────────────────────────────────────────────
    cached = _load_cache(audio_path)

    if cached is not None:
        return cached

    # ── token check ───────────────────────────────────────────────────────────
    hf_token = os.environ.get("HF_TOKEN")

    if not hf_token:
        raise RuntimeError(
            "HF_TOKEN environment variable not set. "
            "In PowerShell, run: $env:HF_TOKEN=\"hf_xxxxx\""
        )

    # ── device selection ──────────────────────────────────────────────────────
    cuda_available = torch.cuda.is_available()

    if cuda_available and device != "cpu":
        device = "cuda"
        print(f"[diarize] running on {torch.cuda.get_device_name(0)}")

    else:
        device = "cpu"
        warnings.warn(
            "[diarize] Running on CPU. Pyannote diarization will be slow.",
            stacklevel=2,
        )

    # ── write temp WAV and run diarization ────────────────────────────────────
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_dir = Path(tmp_dir)
        wav_path = tmp_dir / "audio.wav"

        # Make sure audio is mono float32-ish
        audio = np.asarray(audio)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)

        # Safety clipping before converting to PCM int16
        pcm_int16 = (
            (audio * 32767)
            .clip(-32768, 32767)
            .astype(np.int16)
        )

        from scipy.io.wavfile import write as wav_write

        wav_write(str(wav_path), SR, pcm_int16)

        print("[diarize] loading pyannote pipeline...")

        pipeline = _load_pyannote_pipeline(hf_token)
        pipeline.to(torch.device(device))

        print("[diarize] running diarization...")

        kwargs = {}

        if num_speakers is not None:
            kwargs["num_speakers"] = num_speakers

        if min_speakers is not None:
            kwargs["min_speakers"] = min_speakers

        if max_speakers is not None:
            kwargs["max_speakers"] = max_speakers

        diarization = pipeline(str(wav_path), **kwargs)

        turns = []

        for i, (turn, _, speaker) in enumerate(
            diarization.itertracks(yield_label=True)
        ):
            turns.append(
                {
                    "speaker": str(speaker),
                    "turn_id": i,
                    "start": round(float(turn.start), 3),
                    "end": round(float(turn.end), 3),
                }
            )

    # ── sort and merge tiny same-speaker gaps ─────────────────────────────────
    turns.sort(key=lambda x: x["start"])

    merged = []

    for t in turns:
        if (
            merged
            and merged[-1]["speaker"] == t["speaker"]
            and t["start"] - merged[-1]["end"] < 0.3
        ):
            merged[-1]["end"] = t["end"]

        else:
            merged.append(t)

    for i, t in enumerate(merged):
        t["turn_id"] = i

    n_speakers = len(set(t["speaker"] for t in merged))

    print(f"[diarize] found {n_speakers} speaker(s), {len(merged)} turns")

    _save_cache(audio_path, merged)

    return merged
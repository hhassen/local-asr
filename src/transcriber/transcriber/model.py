"""
model.py — load Qwen3-ASR-0.6B or omniASR-CTC-300M

Both models use their own dedicated packages — neither is loaded via
the standard transformers AutoModel API.

  Qwen/Qwen3-ASR-0.6B       ->  pip install qwen-asr
                                  from qwen_asr import Qwen3ASRModel

  facebook/omniASR-CTC-300M  ->  pip install omnilingual-asr
                                  from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

This module is the single place that knows which package backs each model.
main.py calls load_model() and gets back a (processor, model, model_type) tuple.
processor is always None — neither model uses a HF processor object.
"""

import torch

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Maps HuggingFace model IDs to a backend tag.
MODEL_REGISTRY: dict[str, str] = {
    # Qwen3-ASR family — backed by the `qwen-asr` package
    "Qwen/Qwen3-ASR-0.6B": "qwen",

    # omniASR CTC family — backed by `omnilingual-asr` (fairseq2)
    # indicnode/omniASR-CTC-300M is a straight mirror of facebook/omniASR-CTC-300M,
    # same weights, same API.
    "facebook/omniASR-CTC-300M":  "omniasr",
}


# ---------------------------------------------------------------------------
# Device helper
# ---------------------------------------------------------------------------

def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():   # Apple Silicon
        return "mps"
    return "cpu"


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def _load_qwen(model_id: str, device: str):
    """
    Load a Qwen3-ASR model using the official `qwen-asr` package.

    Language detection is built in — the model returns result.language
    on every transcribe() call.

    Timestamps need the ForcedAligner companion model. Uncomment the two
    forced_aligner lines below when you want word-level offsets (~600 MB extra).
    """
    try:
        from qwen_asr import Qwen3ASRModel
    except ImportError:
        raise ImportError(
            "The qwen-asr package is required for Qwen3-ASR models.\n"
            "Install it with:  pip install qwen-asr"
        )

    dtype = torch.bfloat16 if device in ("cuda", "mps") else torch.float32

    # qwen-asr expects "cuda:0" style, not plain "cuda"
    if device == "cuda":
        device_map = "cuda:0"
    else:
        device_map = device   # "cpu" or "mps"

    model = Qwen3ASRModel.from_pretrained(
        model_id,
        dtype=dtype,
        device_map=device_map,
        max_new_tokens=2048,

        # ForcedAligner intentionally NOT loaded. The aligner adds ~1.7 GB on disk
        # and roughly the same in RAM, but infer_qwen.py calls transcribe() with
        # return_time_stamps=False because alignment is not supported for Arabic
        # (see infer_qwen.py:38). Re-enable by uncommenting the line below — and
        # flip return_time_stamps to True in infer_qwen.py — when you need
        # word-level timestamps on a supported language.
        # forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
    )

    print(f"[model] loaded '{model_id}' (qwen) on {device_map}")
    return model, "qwen"


def _load_omniasr(model_id: str, device: str):
    """
    Load an omniASR-CTC model using the official `omnilingual-asr` package.

    Install:
        pip install omnilingual-asr
        brew install libsndfile        # macOS
        # Windows: see fairseq2 docs

    ASRInferencePipeline expects the canonical model_card name, not the HF
    repo path, so we derive it:
        "facebook/omniASR-CTC-300M"  ->  "omniASR_CTC_300M"
        "indicnode/omniASR-CTC-300M" ->  "omniASR_CTC_300M"

    Language must be passed explicitly as a BCP-47 / flores code like
    "eng_Latn" — the CTC model does NOT auto-detect language.
    """
    try:
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    except ImportError:
        raise ImportError(
            "The omnilingual-asr package is required for omniASR models.\n"
            "Install it with:  pip install omnilingual-asr\n"
            "macOS also needs:  brew install libsndfile"
        )

    # "facebook/omniASR-CTC-300M" -> "omniASR_CTC_300M"
    basename   = model_id.split("/")[-1]
    model_card = basename.replace("-", "_")

    model = ASRInferencePipeline(model_card=model_card)

    print(f"[model] loaded '{model_id}' (omniasr) via model_card='{model_card}'")
    return model, "omniasr"


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def load_model(model_id: str, device: str | None = None):
    """
    Load either a Qwen3-ASR or omniASR-CTC model.

    Returns:
        model      : the loaded model object
        model_type : "qwen" | "omniasr"

    Raises:
        ValueError  if model_id is not in MODEL_REGISTRY
        ImportError if the required backend package is not installed
    """
    device     = device or get_device()
    model_type = MODEL_REGISTRY.get(model_id)

    if model_type is None:
        supported = "\n  ".join(MODEL_REGISTRY.keys())
        raise ValueError(
            f"Unknown model '{model_id}'.\n"
            f"Supported models:\n  {supported}"
        )

    if model_type == "qwen":
        return _load_qwen(model_id, device)

    if model_type == "omniasr":
        return _load_omniasr(model_id, device)

    raise ValueError(f"Unhandled model_type '{model_type}'")
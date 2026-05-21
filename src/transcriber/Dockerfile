# Local transcriber image — CPU-only.
#
# Apple Silicon note: Docker Desktop has no Metal / GPU passthrough, so MPS
# is not available inside the container. model.py's get_device() falls back
# to "cpu". Expect ~real-time on Qwen3-ASR-0.6B for short clips, slower on
# longer audio.
#
# Build:
#   docker build -t local-transcriber src/transcriber
#
# Run (mount the directory containing your audio so outputs land on the host):
#   docker run --rm \
#     -v "$PWD/work:/work" \
#     -e HF_TOKEN=hf_xxxxxxxxxxxxxxxxx \
#     local-transcriber /work/audio.mp3 --diarize

FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Cache HF model downloads under /work so they survive container restarts
    # when /work is bind-mounted from the host.
    HF_HOME=/work/.hf-cache

# ffmpeg for audio decode. We deliberately do NOT install build-essential /
# git here — every Python dep in the next layer (torch, scipy, pyannote,
# qwen-asr) ships arm64 wheels on PyPI, so we don't need a C/C++ toolchain.
# If a future dep does need to compile from source, add `git build-essential`
# back to this layer.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN pip install --upgrade pip setuptools wheel

# Python deps — installed in their own layer so source edits don't bust this
# (expensive) cache. Plain torch from PyPI = CPU build with arm64 wheels.
RUN pip install \
        "torch>=2.2" \
        "transformers>=4.45" \
        "accelerate>=0.30" \
        "numpy>=1.26" \
        "scipy" \
        "qwen-asr" \
        "pyannote.audio==3.4.0"

# Optional: omniASR-CTC backend. Currently disabled because main.py imports
# `transcriber.infer_omniasr` but the file is named `infer_ctc.py` — selecting
# `--model facebook/omniASR-CTC-300M` will ImportError until the rename
# (root README issue #1) is applied.
# RUN pip install "omnilingual-asr"

WORKDIR /app
COPY transcriber/ /app/transcriber/
COPY main.py /app/main.py

# Put the transcriber package on sys.path without needing `pip install -e .`
# (setup.py is incomplete — root README issue #3).
ENV PYTHONPATH=/app

# Default working directory: bind-mount host audio here.
WORKDIR /work

ENTRYPOINT ["python", "/app/main.py"]
CMD ["--help"]

# Irodori-TTS (v4.1-Small) as a RunPod Serverless worker.
# Builds the official Irodori-TTS-Server (MIT) and adds a thin RunPod
# handler that proxies job requests to its OpenAI-compatible API.
FROM nvidia/cuda:12.8.1-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    IRODORI_TTS_BACKEND=cu128 \
    IRODORI_HF_CHECKPOINT=Aratako/Irodori-TTS-v4.1-Small \
    IRODORI_PRELOAD=true

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 python3-pip git curl ffmpeg \
    && rm -rf /var/lib/apt/lists/*

# uv (used by the upstream server project)
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Official server, pinned to the commit verified on 2026-11-28.
RUN git clone https://github.com/Aratako/Irodori-TTS-Server.git . \
    && git checkout b3c34e13f1c5a0c064bb8922e040c32e26dc6d1d \
    && uv sync --extra cu128

# RunPod SDK for the wrapper handler (installed into the same venv).
RUN uv pip install --python .venv/bin/python runpod requests

COPY handler.py /app/handler.py

CMD [".venv/bin/python", "-u", "handler.py"]

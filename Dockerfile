FROM nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive
ENV UV_PROJECT_ENVIRONMENT=/app/RelayVSR/.venv

RUN apt-get update && apt-get install -y \
    git curl ca-certificates ffmpeg \
    && rm -rf /var/lib/apt/lists/*

RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:$PATH"

WORKDIR /app

RUN git clone https://github.com/kopperx/RelayVSR.git

WORKDIR /app/RelayVSR

RUN uv python install 3.11 \
    && uv sync --locked --extra cu128 \
    && uv pip install --python .venv/bin/python runpod

COPY handler.py /app/RelayVSR/handler.py

CMD ["uv", "run", "--no-sync", "python", "-u", "handler.py"]

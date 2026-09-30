# Lightweight image for the vlm-bench CLI itself. This does NOT need CUDA or
# torch — it only needs to install ollama's HTTP API (the ollama server runs
# in its own sidecar container, see docker-compose.yml). Cosmos Edge (which
# does need torch/CUDA) is a separate follow-up: `pip install -e .[cosmos-edge]`
# plus NVIDIA's l4t-pytorch base image, not covered by this Dockerfile yet.
FROM python:3.12-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY pyproject.toml .
COPY vlm_bench ./vlm_bench
COPY config ./config

RUN pip install --no-cache-dir -e .

# Run as a non-root user matching the common default first-user UID on a
# fresh Ubuntu/JetPack install (1000) — otherwise every file this container
# writes into the bind-mounted ./data volume comes out owned by root on the
# host, which you then need sudo to touch or delete.
RUN useradd --create-home --uid 1000 vlmbench
USER vlmbench

# No CMD — every invocation is one benchmark subcommand, run explicitly via
# `docker compose run --rm vlm-bench <subcommand> ...` (see the runbook).
ENTRYPOINT ["vlm-bench"]

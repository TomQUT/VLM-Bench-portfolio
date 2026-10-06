#!/usr/bin/env bash
# Runs the Ollama models from a clean state. Ollama is restarted before each
# model, so no loaded model, KV cache, or prompt cache carries over. Frames are
# re-extracted with --force-extract. Cosmos 3 Edge runs separately, after login.
set -euo pipefail

cd "$(dirname "$0")/.."
export PATH="$PWD/.venv/bin:$PATH"

VIDEOS="data/videos"
OLLAMA_URL="http://127.0.0.1:11435"
MODELS=(rtx3070-qwen35-4b rtx3070-qwen35-2b rtx3070-cosmos-reason2-2b)

for name in "${MODELS[@]}"; do
  docker compose restart ollama >/dev/null
  until curl -fsS "$OLLAMA_URL" >/dev/null 2>&1; do sleep 1; done
  vlm-bench run --config "config/$name.yaml" --videos "$VIDEOS" --force-extract --out "$name.json"
done

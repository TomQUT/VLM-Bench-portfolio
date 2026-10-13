#!/usr/bin/env bash
# Starts vLLM with Cosmos-Reason2-2B on port 8000, set up for 5-image and
# 5-frame-video windows. Leave it running in its own terminal; Ctrl+C stops it.
# The model is gated: accept its licence on huggingface.co, then log in once:
#   .venv-vllm/bin/hf auth login     (token is stored in ./.hf)
# Usage: scripts/serve_vllm.sh [model, default nvidia/Cosmos-Reason2-2B]
set -euo pipefail

cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.hf"
export LD_LIBRARY_PATH="$PWD/.venv-vllm/lib/python3.10/site-packages/nvidia/cu12/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# vLLM compiles the model with torch.compile -> Triton. The Jetson Triton
# wheel ships no CUDA headers and should use JetPack's ptxas for the Orin.
export CPATH="/usr/local/cuda/include${CPATH:+:$CPATH}"
export TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas

# --media-io-kwargs: decode every frame of a clip (no resampling).
# --gpu-memory-utilization 0.5: the GPU shares the board's 61 GB with everyone else.
# --no-enable-prefix-caching: every call pays its full prompt, like a fresh
#   trigger would, and vllm 0.20.0 crashes on Qwen3-VL when a cached prefix
#   shortens a multimodal prefill ("Requested more deepstack tokens than
#   available in buffer: num_tokens=336 > ...=323").
exec .venv-vllm/bin/vllm serve "${1:-nvidia/Cosmos-Reason2-2B}" \
  --served-model-name cosmos-reason2-2b \
  --host 127.0.0.1 --port 8000 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.5 \
  --reasoning-parser qwen3 \
  --limit-mm-per-prompt '{"image": 5, "video": 1}' \
  --media-io-kwargs '{"video": {"num_frames": -1}}' \
  --no-enable-prefix-caching

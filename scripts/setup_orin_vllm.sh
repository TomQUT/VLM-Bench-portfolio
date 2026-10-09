#!/usr/bin/env bash
# One-time vLLM setup on the Orin without Docker: NVIDIA's Jetson vLLM wheel
# in its own venv (.venv-vllm), so the working .venv is never touched.
# torch is pinned with a constraints file so vLLM's dependencies can't swap it
# for another build. vllm 0.20.0's Jetson wheel is built against torch 2.11
# (with 2.10, `import vllm._C` fails: undefined symbol c10::MessageLogger).
set -euo pipefail

cd "$(dirname "$0")/.."

INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126"
TORCH_VERSION="${TORCH_VERSION:-2.11.0}"
VLLM_VERSION="${VLLM_VERSION:-0.20.0}"
case "$TORCH_VERSION" in
  2.10.0) TORCHVISION_VERSION=0.25.0 ;;
  2.11.0) TORCHVISION_VERSION=0.26.0 ;;
  *) echo "no torchvision mapping for torch $TORCH_VERSION" >&2; exit 2 ;;
esac

[ -d .venv-vllm ] || python3 -m venv .venv-vllm
PIP=".venv-vllm/bin/pip --no-cache-dir --progress-bar on"
CONSTRAINTS=$(mktemp)
# apache-tvm-ffi: vllm 0.20.0 pins 0.1.9 (FlashInfer uses it).
printf 'torch==%s\ntorchvision==%s\napache-tvm-ffi==0.1.9\n' "$TORCH_VERSION" "$TORCHVISION_VERSION" > "$CONSTRAINTS"

$PIP install -U pip
$PIP install "torch==$TORCH_VERSION" "torchvision==$TORCHVISION_VERSION" --index-url "$INDEX"
# --no-deps: see setup_orin.sh; a pip cuBLAS 12.9 breaks every matmul on the Orin.
$PIP install --no-deps "nvidia-cudss-cu12==0.7.1.6"
$PIP install "vllm==$VLLM_VERSION" -c "$CONSTRAINTS" --index-url "$INDEX"
# The Jetson wheel doesn't declare xgrammar, but the server imports it at
# startup. 0.2.5.post1 is the newest that accepts apache-tvm-ffi 0.1.9.
$PIP install "xgrammar==0.2.5.post1" -c "$CONSTRAINTS" --extra-index-url "$INDEX"
# Not declared by the wheel either, but vLLM compiles the model through it.
$PIP install "triton==3.6.0" -c "$CONSTRAINTS" --index-url "$INDEX"
# vLLM's own dependencies can bring the desktop cuBLAS back; JetPack's must win.
.venv-vllm/bin/pip uninstall -y -q nvidia-cublas-cu12 2>/dev/null || true

export LD_LIBRARY_PATH="$PWD/.venv-vllm/lib/python3.10/site-packages/nvidia/cu12/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
.venv-vllm/bin/python -c "
import torch, vllm, vllm._C, vllm.entrypoints.openai.api_server
assert torch.cuda.is_available(), 'torch has no CUDA'
x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16)
assert float((x @ x).float().sum()) != 0, 'cuBLAS matmul failed'
print('vllm', vllm.__version__, 'torch', torch.__version__, 'CUDA ok')"
du -sh .venv-vllm
df -h . | tail -1

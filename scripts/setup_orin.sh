#!/usr/bin/env bash
# One-time setup on an Orin running JetPack 6, without Docker or sudo:
# a venv with NVIDIA's CUDA torch build, and ollama's Jetson build, both
# inside this repo folder. Usage: scripts/setup_orin.sh
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/orin_env.sh

TORCH_INDEX="https://pypi.jetson-ai-lab.io/jp6/cu126"
OLLAMA_RELEASE="https://github.com/ollama/ollama/releases/latest/download"

echo "== Python venv"
[ -d .venv ] || python3 -m venv .venv
export PIP_NO_CACHE_DIR=1   # the eMMC is small; don't keep a second copy of every wheel
pip install -q -U pip
# Same versions as ~/cosmos-server-env, the setup already working on this board.
pip install -q "torch==2.10.0" "torchvision==0.25.0" --index-url "$TORCH_INDEX"
# --no-deps: its cuda-toolkit dependency pulls in a desktop cuBLAS 12.9, which
# torch then loads instead of JetPack's and which fails on the Orin
# (CUBLAS_STATUS_ALLOC_FAILED in cublasCreate on the first matmul).
pip install -q --no-deps "nvidia-cudss-cu12==0.7.1.6"
pip install -q -e ".[cosmos-edge]" zstandard
python3 -c "import torch; assert torch.cuda.is_available(), 'torch has no CUDA'; x = torch.randn(64, 64, device='cuda', dtype=torch.bfloat16); assert float((x @ x).float().sum()) != 0; print('torch', torch.__version__, 'CUDA + cuBLAS ok')"

echo "== ffmpeg"
if ! command -v ffmpeg >/dev/null; then
  pip install -q imageio-ffmpeg
  ln -sf "$(python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" .venv/bin/ffmpeg
fi
ffmpeg -version | head -1

echo "== ollama (Jetson build)"
if [ ! -x ollama/bin/ollama ]; then
  mkdir -p ollama
  for asset in ollama-linux-arm64.tar.zst ollama-linux-arm64-jetpack6.tar.zst; do
    curl -fL -o "ollama/$asset" "$OLLAMA_RELEASE/$asset"
    python3 -c "import sys, tarfile, zstandard
with open(sys.argv[1], 'rb') as f, zstandard.ZstdDecompressor().stream_reader(f) as z:
    tarfile.open(fileobj=z, mode='r|').extractall(sys.argv[2])" "ollama/$asset" ollama
    rm "ollama/$asset"
  done
  # The generic arm64 archive also ships CUDA builds for desktop/server GPUs;
  # the Orin only uses cuda_jetpack6, so drop the rest (~2.1 GB).
  rm -rf ollama/lib/ollama/cuda_v12 ollama/lib/ollama/cuda_v13
fi
ollama --version 2>/dev/null || true

df -h . | tail -1
echo "Done. Next: source scripts/orin_env.sh && vlm-bench setup-cosmos-edge --config config/orin-cosmos-edge.yaml"

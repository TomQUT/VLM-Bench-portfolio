#!/usr/bin/env bash
# Live-mode run on the Orin from a fresh copy of this repo (e.g. off a USB).
# Reuses the venv, ollama build and models from the existing install, so
# nothing is downloaded. Sets 50W (not MAXN: MAXN tripped over-current 37x),
# then runs Cosmos Reason 2 2B and qwen3.5:4b live on every clip.
# Usage: bash scripts/run_orin_live_usb.sh
#   OLD_REPO=/path/to/existing/VLM-Bench bash scripts/run_orin_live_usb.sh
set -euo pipefail

cd "$(dirname "$0")/.."
OLD_REPO="${OLD_REPO:-$HOME/LeHoangNamKhanh/VLM-Bench}"
chmod +x scripts/*.sh  # execute bits don't survive a FAT32 USB

echo "== Reusing the existing install in $OLD_REPO"
for item in .venv ollama; do
  if [ ! -e "$item" ]; then
    if [ ! -e "$OLD_REPO/$item" ]; then
      echo "Missing $OLD_REPO/$item. Set OLD_REPO=<existing VLM-Bench folder>," >&2
      echo "or run scripts/setup_orin.sh here first (needs internet)." >&2
      exit 1
    fi
    ln -s "$OLD_REPO/$item" "$item"
  fi
done
source scripts/orin_env.sh
# The venv's vlm-bench is an editable install of the OLD folder; this makes it
# import this folder's code (which has run-live) instead.
export PYTHONPATH="$PWD"
python3 -c "import os, vlm_bench, vlm_bench.live; assert os.path.dirname(vlm_bench.__file__) == os.path.join(os.getcwd(), 'vlm_bench'), vlm_bench.__file__"
echo "vlm_bench code: $PWD/vlm_bench"

echo "== Freeing memory and port 11435"
pkill -f "vllm serve" || true
for pid in $(pgrep -x ollama || true); do
  [ "$(readlink -f "/proc/$pid/exe")" = "$(readlink -f ollama/bin/ollama)" ] && kill "$pid" || true
done
sleep 2

echo "== Power mode: 50W"
sudo nvpmodel -m 3
nvpmodel -q | head -1
nvpmodel -q | grep -q "MODE_50W" || { echo "Not in MODE_50W; stopping." >&2; exit 1; }

scripts/run_orin_suite.sh --live orin-cosmos-reason2-2b orin-qwen35-4b

OUT="data/results/orin-live-50w"
mkdir -p "$OUT"
cp data/results/orin/*-live*.json data/results/orin/power.log* data/results/orin/suite.log \
   data/results/orin/ollama_ps.log data/results/orin/*.env.md "$OUT"/ 2>/dev/null || true
echo
echo "Done. Copy this folder back onto the USB: $PWD/$OUT"

#!/usr/bin/env bash
# Orin AGX version of run_test_suite.sh: the same four models from a clean
# state, without Docker (run scripts/setup_orin.sh once first). Results go to
# data/results/orin/, with console output in suite.log and power in power.log.
# Cosmos 3 Edge only runs with --cosmos-edge, last, with ollama stopped.
# --live plays each clip in real time instead (vlm-bench run-live) and writes
# <config>-live.json plus <config>-live-summary.json with detection delays.
# Usage: scripts/run_orin_suite.sh [--cosmos-edge | --live] [config ...]
#   e.g. scripts/run_orin_suite.sh --live orin-cosmos-reason2-2b orin-qwen35-4b
#   e.g. scripts/run_orin_suite.sh orin-cosmos-reason2-2b   (just that model)
#        scripts/run_orin_suite.sh orin-hf-cosmos-reason2-2b-images orin-hf-cosmos-reason2-2b-video
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/orin_env.sh

OLLAMA_MODELS_CONFIGS=(orin-qwen35-4b orin-qwen35-2b orin-cosmos-reason2-2b)
RESULTS_DIR="data/results/orin"
GPU_LOG="$RESULTS_DIR/ollama_ps.log"
SERVE_LOG="$RESULTS_DIR/ollama_serve.log"
OLLAMA_PID=""
RUN_COSMOS_EDGE=false
LIVE=false
if [ "${1:-}" = "--cosmos-edge" ]; then RUN_COSMOS_EDGE=true; shift; fi
if [ "${1:-}" = "--live" ]; then LIVE=true; shift; fi
SUFFIX=""
$LIVE && SUFFIX="-live"
[ $# -gt 0 ] && OLLAMA_MODELS_CONFIGS=("$@")

mkdir -p "$RESULTS_DIR"
touch "$GPU_LOG"
exec > >(tee -a "$RESULTS_DIR/suite.log") 2>&1

# Power and temperature every 500 ms, tagged per model; it stops with the suite.
# A rerun replaces those models' earlier samples rather than mixing with them.
for name in "${OLLAMA_MODELS_CONFIGS[@]}"; do
  [ -f "$RESULTS_DIR/power.log" ] && sed -i "/^$name$SUFFIX /d" "$RESULTS_DIR/power.log"
done
scripts/power_log.sh "$RESULTS_DIR/power.log" $$ &

# An ollama left running from this folder (e.g. after a manual pull) would
# hold port 11435 and stop each model from getting a fresh server.
for pid in $(pgrep -x ollama || true); do
  [ "$(readlink "/proc/$pid/exe")" = "$PWD/ollama/bin/ollama" ] && kill "$pid"
done

model_name() {
  grep -m1 -- '- name:' "config/$1.yaml" | sed -E 's/.*name: *"?([^"]*)"?.*/\1/'
}

stop_ollama() {
  if [ -n "$OLLAMA_PID" ]; then
    kill "$OLLAMA_PID" 2>/dev/null || true
    wait "$OLLAMA_PID" 2>/dev/null || true
    OLLAMA_PID=""
  fi
}

start_ollama() {
  stop_ollama
  ollama serve >> "$SERVE_LOG" 2>&1 &
  OLLAMA_PID=$!
  until ollama list >/dev/null 2>&1; do sleep 1; done
}

trap stop_ollama EXIT

for name in "${OLLAMA_MODELS_CONFIGS[@]}"; do
  # transformers configs (hf_vlm, e.g. images vs video) run in-process, no ollama.
  if grep -q "^hf_vlm:" "config/$name.yaml"; then
    stop_ollama
    scripts/snapshot_env.sh "$RESULTS_DIR/$name.env.md" "config/$name.yaml"
    echo "== $name (transformers)"
    vlm-bench run-hf --config "config/$name.yaml" --videos data/videos --force-extract --out "$name.json"
    continue
  fi

  model=$(model_name "$name")
  scripts/snapshot_env.sh "$RESULTS_DIR/$name.env.md" "config/$name.yaml"
  echo "== $name ($model)"

  # Pull only when missing, so a run needs no network once models are local.
  start_ollama
  ollama show "$model" >/dev/null 2>&1 || ollama pull "$model"
  start_ollama

  if $LIVE; then
    vlm-bench run-live --config "config/$name.yaml" --videos data/videos \
      --force-extract --out "$name-live.json"
  else
    vlm-bench run --config "config/$name.yaml" --videos data/videos \
      --force-extract --out "$name.json"
  fi

  # Expect "100% GPU"; anything else means ollama fell back to the CPU.
  echo "== $name" >> "$GPU_LOG"
  ollama ps | tee -a "$GPU_LOG"
  if ! ollama ps | grep -q "100% GPU"; then
    echo "WARNING: $model did not run fully on the GPU; see $GPU_LOG" >&2
  fi
done
stop_ollama

if [ "$RUN_COSMOS_EDGE" = false ]; then
  echo "Done. Results are in $RESULTS_DIR/."
  exit 0
fi

echo "== orin-cosmos-edge (nvidia/Cosmos3-Edge)"
vlm-bench run-cosmos-edge --config config/orin-cosmos-edge.yaml \
  --videos data/videos --force-extract --out orin-cosmos-edge.json

echo "Done. Results are in $RESULTS_DIR/."

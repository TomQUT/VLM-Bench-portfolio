#!/usr/bin/env bash
# Runs the benchmark against a vLLM server that is already up on port 8000
# (see docs/orin-agx.md), with the same power logging as run_orin_suite.sh.
# Usage: scripts/run_orin_vllm.sh [--frame-height N]   (start scripts/serve_vllm.sh first)
set -euo pipefail

cd "$(dirname "$0")/.."
source scripts/orin_env.sh

NAME="orin-vllm-cosmos-reason2-2b"
EXTRA_ARGS=("$@")
if [ "${1:-}" = "--frame-height" ]; then NAME="$NAME-${2}p"; fi
RESULTS_DIR="data/results/orin"

mkdir -p "$RESULTS_DIR"
exec > >(tee -a "$RESULTS_DIR/suite.log") 2>&1

if ! curl -fsS http://127.0.0.1:8000/v1/models >/dev/null; then
  echo "No vLLM server on port 8000; start scripts/serve_vllm.sh in another terminal first." >&2
  exit 1
fi

[ -f "$RESULTS_DIR/power.log" ] && sed -i "/^$NAME /d" "$RESULTS_DIR/power.log"
scripts/power_log.sh "$RESULTS_DIR/power.log" $$ &

scripts/snapshot_env.sh "$RESULTS_DIR/$NAME.env.md" config/orin-vllm-cosmos-reason2-2b.yaml
echo "== $NAME"
vlm-bench run-vllm --config config/orin-vllm-cosmos-reason2-2b.yaml --videos data/videos \
  --force-extract --out "$NAME.json" "${EXTRA_ARGS[@]}"
echo "Done. Results are in $RESULTS_DIR/."

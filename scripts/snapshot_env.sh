#!/usr/bin/env bash
# Records everything that could change a result, next to the results:
# hardware, power mode and clocks, thermals, OS/driver/CUDA, every library
# version in both venvs, the model revision, the vLLM server's settings and
# startup log, the benchmark config, git state and what else is running.
# Usage: scripts/snapshot_env.sh <out-file> [config.yaml ...]
set -uo pipefail

cd "$(dirname "$0")/.."
OUT="$1"; shift
mkdir -p "$(dirname "$OUT")"

section() { printf '\n## %s\n' "$1"; }
cat_if() { [ -r "$1" ] && cat "$1" || echo "(unreadable: $1)"; }

{
  echo "# Environment snapshot"
  echo "taken: $(date --iso-8601=seconds)   clock synced: $(timedatectl show -p NTPSynchronized --value 2>/dev/null)"
  echo "uptime: $(uptime -p)   load: $(cut -d' ' -f1-3 /proc/loadavg)"

  section "Hardware"
  echo "model: $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
  head -1 /etc/nv_tegra_release 2>/dev/null
  echo "kernel: $(uname -r)"
  echo "cpu cores: $(nproc)   ram: $(free -h | awk '/Mem:/{print $2}')"
  echo "disk free: $(df -h / | awk 'NR==2{print $4" of "$2}')"

  section "Power and clocks"
  nvpmodel -q 2>/dev/null | head -2
  for f in /sys/devices/platform/gpu.0/devfreq/*; do
    echo "gpu: cur $(cat_if "$f/cur_freq") min $(cat_if "$f/min_freq") max $(cat_if "$f/max_freq") governor $(cat_if "$f/governor")"
  done
  for c in /sys/devices/system/cpu/cpu[0-9]*; do
    [ -r "$c/cpufreq/scaling_cur_freq" ] && printf '%s:%s/%s/%s ' "${c##*/}" \
      "$(cat "$c/cpufreq/scaling_cur_freq")" "$(cat "$c/cpufreq/scaling_max_freq")" "$(cat "$c/cpufreq/scaling_governor")"
  done; echo "  (cpu: cur/max kHz/governor)"
  echo "emc (memory) clock: $(cat_if /sys/kernel/debug/bpmp/debug/clk/emc/rate 2>/dev/null | head -1)"
  echo "fan pwm (0-255): $(cat /sys/devices/platform/pwm-fan/hwmon/*/pwm1 2>/dev/null)"
  echo "over-current events (oc1,oc2,oc3): $(cat /sys/class/hwmon/hwmon*/oc*_event_cnt 2>/dev/null | paste -sd, -)"
  echo "jetson_clocks: clocks are locked only if gpu cur == max above while idle"

  section "Thermals (C)"
  for z in /sys/class/thermal/thermal_zone*; do
    t=$(cat "$z/temp" 2>/dev/null); [ "${t:-0}" -gt 0 ] 2>/dev/null && printf '%s=%s ' "$(cat "$z/type")" "$((t / 1000))"
  done; echo

  section "Memory"
  free -m
  echo "tegrastats sample: $(timeout 2 tegrastats --interval 1000 2>/dev/null | head -1)"

  section "Driver and CUDA"
  nvidia-smi 2>/dev/null | sed -n '3p'
  ls /usr/local/cuda/lib64 2>/dev/null | grep -E '^lib(cudart|cublas|cudnn)\.so\.[0-9]+\.[0-9]' | tr '\n' ' '; echo
  echo "nvcc: $(/usr/local/cuda/bin/nvcc --version 2>/dev/null | tail -1)"

  section "Python environments"
  for venv in .venv .venv-vllm; do
    [ -x "$venv/bin/python" ] || continue
    echo "### $venv ($("$venv/bin/python" --version 2>&1))"
    "$venv/bin/pip" list 2>/dev/null | grep -iE '^(torch|torchvision|triton|transformers|vllm|xgrammar|flashinfer|apache-tvm-ffi|accelerate|huggingface.hub|tokenizers|safetensors|numpy|pillow|nvidia-[a-z0-9-]+|imageio-ffmpeg) '
  done
  echo "ffmpeg: $(ffmpeg -version 2>/dev/null | head -1)"

  section "Ollama"
  echo "$(ollama --version 2>/dev/null | tail -1)   host: ${OLLAMA_HOST:-}   cuda builds: $(ls ollama/lib/ollama 2>/dev/null | grep cuda | tr '\n' ' ')"
  ollama list 2>/dev/null

  section "Models on disk (Hugging Face cache revisions)"
  for d in .hf/hub/models--*; do
    [ -d "$d" ] && echo "${d##*/models--}: revision $(cat "$d/refs/main" 2>/dev/null)  size $(du -sh "$d" | cut -f1)"
  done

  section "vLLM server"
  if curl -sf --max-time 3 http://127.0.0.1:8000/v1/models >/dev/null; then
    echo "up on :8000, serving: $(curl -s http://127.0.0.1:8000/v1/models | grep -oE '"id":"[^"]*"|"root":"[^"]*"|"max_model_len":[0-9]+' | tr '\n' ' ')"
    echo "command: $(pgrep -af '[v]llm serve' | head -1 | cut -d' ' -f2-)"
    grep -hE "non-default args|Resolved architecture|max model len|Asynchronous scheduling|attention backend|Using .*backend|Model loading took|torch.compile took|KV cache memory|KV cache size|Maximum concurrency|Graph capturing finished|init engine" \
      data/results/orin/vllm_serve.log 2>/dev/null | sed -E 's/^\([A-Za-z]+ pid=[0-9]+\) //' | cut -c1-400
  else
    echo "not running"
  fi

  section "Other GPU / heavy processes"
  ps -eo pid,user,pcpu,pmem,etime,comm --sort=-pmem | head -8

  section "Network"
  echo "wifi: $(iwconfig wlan0 2>/dev/null | grep -oE 'ESSID:"[^"]*"|Signal level=-?[0-9]+ dBm|Bit Rate=[0-9.]+ [MG]b/s' | tr '\n' ' ')  ip: $(ip -br addr show wlan0 | awk '{print $3}')"

  section "Code and config"
  echo "git: $(git rev-parse --short HEAD 2>/dev/null || echo 'no .git (copied tree)')"
  for f in vlm_bench/*.py scripts/*.sh labels/clips.csv; do printf '%s %s\n' "$(sha256sum "$f" | cut -c1-12)" "$f"; done
  for cfg in "$@"; do echo "### $cfg"; grep -v '^\s*#' "$cfg" | sed '/^\s*$/d'; done
  echo "videos:"; for v in data/videos/*; do echo "  $(sha256sum "$v" | cut -c1-12) $(ffprobe -v error -select_streams v -show_entries stream=width,height,r_frame_rate,nb_frames -of csv=p=0 "$v" 2>/dev/null) $v"; done
} > "$OUT" 2>&1
echo "environment snapshot -> $OUT"

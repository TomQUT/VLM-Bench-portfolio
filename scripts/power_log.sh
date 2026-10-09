#!/usr/bin/env bash
# Appends tegrastats every 500 ms, each line tagged with the config being benchmarked
# ("idle" between models), the GPU clock and the over-current throttle count,
# until the process that started it exits.
# Usage: scripts/power_log.sh <logfile> [pid-to-watch, default: parent]
cd "$(dirname "$0")/.."
WATCH_PID="${2:-$PPID}"
{ date; nvpmodel -q | head -1; echo "gpu_max_hz $(cat /sys/devices/platform/gpu.0/devfreq/*/max_freq)"; } >> "$1.info"
tegrastats --interval 500 | while read -r line; do
  # Tag = the results file name (--out), so each sample matches its JSON.
  config=$(pgrep -af "[v]lm-bench run" | grep -oE -- "--out [a-z0-9-]+" | head -1 | cut -d" " -f2)
  oc_events=$(cat /sys/class/hwmon/hwmon*/oc*_event_cnt 2>/dev/null | paste -sd, -)
  echo "${config:-idle} gpu_hz=$(cat /sys/devices/platform/gpu.0/devfreq/*/cur_freq) oc=$oc_events $line"
  kill -0 "$WATCH_PID" 2>/dev/null || break
done >> "$1"

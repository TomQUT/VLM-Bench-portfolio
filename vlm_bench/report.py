"""
<summary>
Prints a mean-wall-time-per-call summary after a benchmark run. For a full
report with plots/tables, see report.py at the repo root.
</summary>
"""
from collections import defaultdict


def summarize(results):
    """
    <summary>Prints mean wall time per (model, prompt, video) group.</summary>
    <param name="results">List of result records from a benchmark run.</param>
    """
    grouped_wall_times = defaultdict(list)
    for record in results:
        if record.get("ok"):
            key = (record["model"], record["prompt"], record.get("video", "?"))
            grouped_wall_times[key].append(record["wall_s"])

    print("\n--- summary (mean wall time per call) ---")
    for (model, prompt, video), wall_times in sorted(grouped_wall_times.items()):
        mean_wall_time = sum(wall_times) / len(wall_times)
        print(f"{model:24s} {prompt:4s} {video:24s}  mean {mean_wall_time:6.1f}s  n={len(wall_times)}")

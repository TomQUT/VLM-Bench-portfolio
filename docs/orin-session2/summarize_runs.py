"""Markdown table of mean per-call speed + thermals for result folders.
Usage: python3 summarize_runs.py <results root> <folder> [<folder> ...]
Each folder holds orin-vllm-cosmos-reason2-2b.json (or orin-cosmos-reason2-2b.json) and thermals.txt.
"""
import json
import os
import re
import statistics
import sys

root, folders = sys.argv[1], sys.argv[2:]
print("| Run | Prompt | Calls ok | Time per call | Slowest | Prefill | Generation | Hit 512 | "
      "GPU+SoC avg / peak | Energy per call | Max tj | Over-current |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
for folder in folders:
    path = os.path.join(root, folder)
    result_file = next(f for f in ("orin-vllm-cosmos-reason2-2b.json", "orin-cosmos-reason2-2b.json")
                       if os.path.exists(os.path.join(path, f)))
    records = json.load(open(os.path.join(path, result_file)))
    thermals = open(os.path.join(path, "thermals.txt")).read()
    power = re.search(r"power on average: (\d+) mW, peak (\d+) mW", thermals)
    avg_w, peak_w = int(power.group(1)) / 1000, int(power.group(2)) / 1000
    max_tj = re.search(r"tj\s+temp\s+start\s+[\d.]+C\s+max\s+([\d.]+)C", thermals).group(1)
    oc = re.search(r"during this run \(oc1,oc2,oc3\): (\S+)", thermals).group(1)
    for prompt in ("json", "open"):
        calls = [r for r in records if r["prompt"] == prompt]
        ok = [r for r in calls if r.get("ok")]
        if not ok:
            print(f"| {folder} | {prompt} | 0/{len(calls)} | | | | | | | | | |")
            continue
        mean = lambda key: statistics.mean(r[key] for r in ok if r.get(key) is not None)
        wall = mean("wall_s")
        print(f"| {folder} | {prompt} | {len(ok)}/{len(calls)} | {wall:.2f} s | {max(r['wall_s'] for r in ok):.2f} s "
              f"| {mean('prompt_eval_s'):.2f} s | {mean('tok_per_s'):.1f} tok/s "
              f"| {sum(r['gen_tokens'] >= 512 for r in ok)} | {avg_w:.1f} W / {peak_w:.1f} W "
              f"| ~{avg_w * wall:.0f} J | {max_tj} C | {oc} |")

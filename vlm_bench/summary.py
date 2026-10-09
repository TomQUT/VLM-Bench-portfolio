"""One table per board: accuracy and speed for every model, side by side.

Each results folder is one board (its name becomes the board column), e.g.
data/results/rtx3070 and data/results/orin. Scores come from the json
prompt, as in vlm_bench.scoring; timings are averaged over successful calls.
Power comes from a power.log in the same folder (scripts/power_log.sh, Jetson
only): module power is VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0, and energy per
call is mean power times mean call time.

Usage:
    python -m vlm_bench.summary data/results/rtx3070 data/results/orin
    python -m vlm_bench.summary data/results/orin --csv data/results/orin/summary.csv
"""
import argparse
import csv
import glob
import os
import re
import statistics

from vlm_bench.scoring import (DEFAULT_LABELS_PATH, fmt, load_labels, load_records,
                               metrics_from_counts, score_records)

COLUMNS = ["board", "model", "window", "frame_height", "calls", "failed", "accuracy", "f1", "brier",
           "json_s", "open_s", "tok_per_s", "gen_tokens", "peak_mem_gb",
           "avg_w", "peak_w", "gpu_w", "j_per_call", "max_temp_c", "oc_events"]
RAIL_RE = {rail: re.compile(rf"{rail} (\d+)mW") for rail in ("VDD_GPU_SOC", "VDD_CPU_CV", "VIN_SYS_5V0")}
TEMP_RE = re.compile(r"tj@([\d.]+)C")
OC_RE = re.compile(r" oc=([\d,]+) ")


def mean_of(records, field):
    """Mean of a numeric field over records that have it, or NaN."""
    values = [r[field] for r in records if isinstance(r.get(field), (int, float))]
    return statistics.mean(values) if values else float("nan")


def load_power_log(results_dir):
    """power.log -> {tag: [(module_w, gpu_w, temp_c, oc_count), ...]}; empty if there's no log."""
    samples = {}
    path = os.path.join(results_dir, "power.log")
    if not os.path.exists(path):
        return samples
    with open(path) as f:
        for line in f:
            rails = {rail: rail_re.search(line) for rail, rail_re in RAIL_RE.items()}
            if not all(rails.values()):
                continue
            temp = TEMP_RE.search(line)
            oc = OC_RE.search(line)
            module_w = sum(int(m.group(1)) for m in rails.values()) / 1000
            samples.setdefault(line.split(" ", 1)[0], []).append(
                (module_w, int(rails["VDD_GPU_SOC"].group(1)) / 1000, float(temp.group(1)) if temp else float("nan"),
                 sum(int(n) for n in oc.group(1).split(",")) if oc else None))
    return samples


def power_columns(samples, ok_records):
    """Mean/peak power, GPU power, energy per call, peak temperature, over-current events."""
    if not samples:
        return {"avg_w": float("nan"), "peak_w": float("nan"), "gpu_w": float("nan"),
                "j_per_call": float("nan"), "max_temp_c": float("nan"), "oc_events": float("nan")}
    avg_w = statistics.mean(s[0] for s in samples)
    oc_counts = [s[3] for s in samples if s[3] is not None]
    return {
        "avg_w": avg_w,
        "peak_w": max(s[0] for s in samples),
        "gpu_w": statistics.mean(s[1] for s in samples),
        "j_per_call": avg_w * mean_of(ok_records, "wall_s"),
        "max_temp_c": max(s[2] for s in samples),
        "oc_events": max(oc_counts) - min(oc_counts) if oc_counts else float("nan"),
    }


def model_row(board, model, records, labels, fps, power_samples=None):
    """Accuracy, timing and power for one model's records on one board."""
    ok_records = [r for r in records if r.get("ok")]
    no_json_calls = {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "skipped": 0, "probs": []}
    scores = metrics_from_counts(score_records(records, labels, fps).get((model, "json"), no_json_calls))
    peak_mems = [r["peak_mem_gb"] for r in ok_records if "peak_mem_gb" in r]
    return {
        "board": board,
        "model": model,
        "window": len(records[0]["window"]),
        "frame_height": records[0].get("frame_height"),
        "calls": len(records),
        "failed": len(records) - len(ok_records),
        "accuracy": scores["accuracy"],
        "f1": scores["f1"],
        "brier": scores["brier"],
        "json_s": mean_of([r for r in ok_records if r["prompt"] == "json"], "wall_s"),
        "open_s": mean_of([r for r in ok_records if r["prompt"] == "open"], "wall_s"),
        "tok_per_s": mean_of(ok_records, "tok_per_s"),
        "gen_tokens": mean_of(ok_records, "gen_tokens"),
        "peak_mem_gb": max(peak_mems) if peak_mems else float("nan"),
        **power_columns(power_samples, ok_records),
    }


def board_rows(results_dir, labels, fps):
    """One row per (model, window size) per JSON file; power is matched by file name."""
    board = os.path.basename(os.path.normpath(results_dir))
    power = load_power_log(results_dir)
    rows = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        tag = os.path.splitext(os.path.basename(path))[0]
        by_run = {}
        for record in load_records([path]):
            key = (record["model"], len(record["window"]), record.get("frame_height") or 0)
            by_run.setdefault(key, []).append(record)
        rows += [model_row(board, model, run_records, labels, fps, power.get(tag))
                 for (model, _, _), run_records in sorted(by_run.items())]
    return sorted(rows, key=lambda row: (row["model"], row["window"], -(row["frame_height"] or 10**6)))


def short_name(model):
    """Drops the hf.co/<user>/ prefix so long GGUF names fit the table."""
    return model.split("/")[-1] if model.startswith("hf.co/") else model


def print_table(rows):
    header = (f"{'board':<9} {'model':<30} {'win':>3} {'res':>4} {'calls':>5} {'fail':>4} {'acc':>5} {'f1':>5} "
              f"{'brier':>5} {'json_s':>6} {'open_s':>6} {'tok/s':>6} {'tokens':>6} {'mem_gb':>6} "
              f"{'avg_w':>6} {'peak_w':>6} {'gpu_w':>6} {'J/call':>7} {'max_C':>5} {'oc':>4}")
    print(header)
    print("-" * len(header))
    for row in rows:
        res = f"{row['frame_height']}p" if row["frame_height"] else "src"
        print(f"{row['board']:<9} {short_name(row['model']):<30} {row['window']:>3} {res:>4} {row['calls']:>5} "
              f"{row['failed']:>4} {fmt(row['accuracy']):>5} {fmt(row['f1']):>5} {fmt(row['brier']):>5} "
              f"{fmt(row['json_s']):>6} {fmt(row['open_s']):>6} {fmt(row['tok_per_s']):>6} "
              f"{fmt(row['gen_tokens']):>6} {fmt(row['peak_mem_gb']):>6} {fmt(row['avg_w']):>6} "
              f"{fmt(row['peak_w']):>6} {fmt(row['gpu_w']):>6} {fmt(row['j_per_call']):>7} {fmt(row['max_temp_c']):>5} {fmt(row['oc_events']):>4}")


def write_csv(rows, csv_path):
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nWrote {csv_path}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results_dirs", nargs="+", help="Results folder(s), one per board.")
    parser.add_argument("--labels", default=DEFAULT_LABELS_PATH, help="Path to the clips.csv labels file.")
    parser.add_argument("--fps", type=float, default=2.0, help="Extraction fps used for these results.")
    parser.add_argument("--csv", default=None, help="Optional path to also write the table as CSV.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    labels = load_labels(args.labels)
    rows = [row for results_dir in args.results_dirs for row in board_rows(results_dir, labels, args.fps)]
    print_table(rows)
    if args.csv:
        write_csv(rows, args.csv)


if __name__ == "__main__":
    main()

"""Scores window_results-style JSON against hand-labeled hazard onsets.

Ground truth comes from labels/clips.csv (one row per clip: onset_s,
critical_s, end_s — see labels/README.md). A window counts as a true
hazard window once its last frame lands at or after onset_s (and, if
end_s is set, before end_s). A clip with no onset_s is a true-negative
clip: every one of its windows is a negative.

The model's answer for a window is its json-prompt response's
"hazard_present" field. The open prompt is free text with no fixed
schema, so it is reported on separately with a crude keyword heuristic
and flagged as rough — don't treat it as equivalent to the json score.

Usage:
    python -m vlm_bench.scoring
    python -m vlm_bench.scoring --labels labels/clips.csv data/results/rtx3070/*.json
    python -m vlm_bench.scoring --csv data/results/rtx3070/scoring_report.csv
    python -m vlm_bench.scoring --window-csv data/results/rtx3070/window_comparison.csv
"""
import argparse
import csv
import glob
import json
import os
import re

DEFAULT_RESULTS_GLOB = "data/results/rtx3070/*.json"
DEFAULT_LABELS_PATH = "labels/clips.csv"
FRAME_NUM_RE = re.compile(r"(\d+)(?=\D*$)")

# Crude, explicitly-not-trusted signal for the open prompt: used only for a
# rough secondary readout, never for the headline accuracy/precision/recall.
HAZARD_WORDS = re.compile(r"\bhazard\b", re.IGNORECASE)
NEGATION_WORDS = re.compile(r"\bno\b.{0,20}\bhazard\b|\bno hazard\b|\bsafe\b", re.IGNORECASE)


def load_labels(labels_path):
    """Returns {clip_filename: {"onset_s": float|None, "critical_s": float|None, "end_s": float|None}}."""
    labels = {}
    with open(labels_path, newline="") as f:
        for row in csv.DictReader(f):
            clip = row["clip"].strip()
            labels[clip] = {
                key: (float(row[key]) if row.get(key, "").strip() else None)
                for key in ("onset_s", "critical_s", "end_s")
            }
    return labels


def last_frame_number(window_frames):
    """"frame-0003.png" -> 3, from the last frame in the window."""
    match = FRAME_NUM_RE.search(window_frames[-1])
    if not match:
        raise ValueError(f"Can't find a frame number in {window_frames[-1]!r}")
    return int(match.group(1))


def first_frame_number(window_frames):
    """"frame-0001.png" -> 1, from the first frame in the window."""
    match = FRAME_NUM_RE.search(window_frames[0])
    if not match:
        raise ValueError(f"Can't find a frame number in {window_frames[0]!r}")
    return int(match.group(1))


def frame_time_s(frame_number, fps):
    """1-indexed frame number -> seconds from clip start."""
    return (frame_number - 1) / fps


def window_midpoint_s(window_frames, fps):
    """The time halfway between a window's first and last frame.

    Using the midpoint (not the last frame) keeps the hazard/no-hazard
    boundary symmetric as window_size changes. The old last-frame rule
    meant a wider window only had to reach *into* the hazard period with
    its final frame to count as fully positive — so widening the window
    mechanically converted "before onset" windows into "hazard" windows
    without the window's content actually changing, biasing accuracy
    upward for no model-quality reason. The midpoint rule instead asks
    "is at least half of what this window shows at or after onset" —
    the same question regardless of how many frames are in the window.
    """
    start_s = frame_time_s(first_frame_number(window_frames), fps)
    end_s = frame_time_s(last_frame_number(window_frames), fps)
    return (start_s + end_s) / 2


def is_hazard_window(video, window_frames, labels, fps):
    """Ground truth for one window, from the clip's labeled onset/end."""
    clip_label = labels.get(video)
    if clip_label is None or clip_label["onset_s"] is None:
        return False  # unlabeled or no-hazard clip: every window is a true negative

    midpoint_s = window_midpoint_s(window_frames, fps)
    if midpoint_s < clip_label["onset_s"]:
        return False
    if clip_label["end_s"] is not None and midpoint_s >= clip_label["end_s"]:
        return False
    return True


def open_prompt_guess(response_text):
    """Rough keyword read of the free-text prompt. Not a substitute for the json score."""
    if NEGATION_WORDS.search(response_text):
        return False
    return bool(HAZARD_WORDS.search(response_text))


def score_records(records, labels, fps):
    """Groups records by (model, prompt) and returns confusion counts for each group."""
    counts = {}  # (model, prompt) -> {"tp":0,"fp":0,"tn":0,"fn":0,"skipped":0}
    for record in records:
        if not record.get("ok"):
            continue
        key = (record["model"], record["prompt"])
        bucket = counts.setdefault(key, {"tp": 0, "fp": 0, "tn": 0, "fn": 0, "skipped": 0, "probs": []})

        truth = is_hazard_window(record["video"], record["window"], labels, fps)

        if record["prompt"] == "json":
            answer = record.get("answer") or {}
            if "hazard_present" not in answer:
                bucket["skipped"] += 1
                continue
            predicted = bool(answer["hazard_present"])
            probability = answer.get("hazard_probability")
            if isinstance(probability, (int, float)):
                bucket["probs"].append((float(probability), truth))
        else:
            predicted = open_prompt_guess(record.get("response", ""))

        if predicted and truth:
            bucket["tp"] += 1
        elif predicted and not truth:
            bucket["fp"] += 1
        elif not predicted and truth:
            bucket["fn"] += 1
        else:
            bucket["tn"] += 1
    return counts


def brier_score(probs):
    """Mean squared error between stated probability and the 0/1 ground truth.
    Lower is better-calibrated; 0 is perfect, 0.25 is what a constant p=0.5 scores."""
    if not probs:
        return float("nan")
    return sum((p - float(truth)) ** 2 for p, truth in probs) / len(probs)


def metrics_from_counts(c):
    total = c["tp"] + c["fp"] + c["tn"] + c["fn"]
    accuracy = (c["tp"] + c["tn"]) / total if total else float("nan")
    precision = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else float("nan")
    recall = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if precision == precision and recall == recall and (precision + recall) else float("nan"))
    brier = brier_score(c["probs"])
    counts_only = {k: v for k, v in c.items() if k != "probs"}
    return {"n": total, "accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1,
            "brier": brier, "n_with_prob": len(c["probs"]), **counts_only}


def window_comparison_rows(records, labels, fps):
    """One row per (video, window), truth plus every json-prompt model's call.

    Lets you see exactly which windows each model got wrong, not just the
    aggregate rate — useful for spotting whether misses cluster around the
    onset (late alert) or are scattered (noisy/unreliable) false negatives.
    """
    json_records = [r for r in records if r["prompt"] == "json" and r.get("ok")]
    models = sorted({r["model"] for r in json_records})

    by_window = {}  # (video, start_frame) -> {"end_s": float, "truth": bool, model: bool|None}
    for r in json_records:
        start_frame = int(FRAME_NUM_RE.search(r["window"][0]).group(1))
        key = (r["video"], start_frame)
        row = by_window.setdefault(key, {
            "end_s": frame_time_s(last_frame_number(r["window"]), fps),
            "truth": is_hazard_window(r["video"], r["window"], labels, fps),
        })
        answer = r.get("answer") or {}
        row[r["model"]] = answer.get("hazard_present")

    rows = []
    for (video, start_frame), row in sorted(by_window.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        out = {"video": video, "window_start_frame": start_frame, "window_end_s": round(row["end_s"], 2),
               "truth": row["truth"]}
        for model in models:
            predicted = row.get(model)
            out[model] = predicted
            out[f"{model} correct"] = (predicted == row["truth"]) if predicted is not None else None
        rows.append(out)
    return rows, models


def write_window_csv(rows, models, csv_path):
    fieldnames = ["video", "window_start_frame", "window_end_s", "truth"]
    for model in models:
        fieldnames += [model, f"{model} correct"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {csv_path}")


def load_records(result_paths):
    records = []
    for path in result_paths:
        with open(path) as f:
            loaded = json.load(f)
        if not isinstance(loaded, list):
            raise ValueError(f"{path} doesn't look like a window_results list")
        records.extend(loaded)
    return records


def print_report(rows):
    header = f"{'model':<24} {'prompt':<6} {'n':>4} {'acc':>6} {'prec':>6} {'rec':>6} {'f1':>6} {'brier':>6}  note"
    print(header)
    print("-" * len(header))
    for row in rows:
        note = "rough (keyword heuristic)" if row["prompt"] != "json" else ""
        if row["skipped"]:
            note = f"{note}; {row['skipped']} window(s) had no parsed hazard_present".strip("; ")
        if row["prompt"] == "json" and row["n_with_prob"] == 0:
            note = f"{note}; no hazard_probability in these results (rerun to get it)".strip("; ")
        print(f"{row['model']:<24} {row['prompt']:<6} {row['n']:>4} "
              f"{fmt(row['accuracy']):>6} {fmt(row['precision']):>6} {fmt(row['recall']):>6} {fmt(row['f1']):>6} "
              f"{fmt(row['brier']):>6}  {note}")


def fmt(x):
    return "n/a" if x != x else f"{x:.2f}"


def write_csv(rows, csv_path):
    fieldnames = ["model", "prompt", "n", "accuracy", "precision", "recall", "f1", "brier", "n_with_prob",
                  "tp", "fp", "tn", "fn", "skipped"]
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fieldnames})
    print(f"\nWrote {csv_path}")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="*", default=None,
                        help=f"Result JSON file(s) to score. Default: {DEFAULT_RESULTS_GLOB}")
    parser.add_argument("--labels", default=DEFAULT_LABELS_PATH, help="Path to the clips.csv labels file.")
    parser.add_argument("--fps", type=float, default=2.0, help="Extraction fps used for these results.")
    parser.add_argument("--csv", default=None, help="Optional path to also write the report as CSV.")
    parser.add_argument("--window-csv", default=None,
                        help="Optional path to write a per-window table: your label vs every model's call.")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)

    result_paths = args.results or sorted(glob.glob(DEFAULT_RESULTS_GLOB))
    if not result_paths:
        raise SystemExit(f"No result files found (looked for {DEFAULT_RESULTS_GLOB}). Pass paths explicitly.")
    if not os.path.exists(args.labels):
        raise SystemExit(f"No labels file at {args.labels}. See labels/README.md.")

    labels = load_labels(args.labels)
    unlabeled_hazard_clips = [clip for clip, v in labels.items() if v["onset_s"] is None]
    if unlabeled_hazard_clips:
        print(f"Note: treating as hazard-free (no onset_s): {', '.join(unlabeled_hazard_clips)}\n")

    records = load_records(result_paths)
    counts = score_records(records, labels, args.fps)

    rows = [{"model": model, "prompt": prompt, **metrics_from_counts(c)}
            for (model, prompt), c in sorted(counts.items())]
    print_report(rows)
    if args.csv:
        write_csv(rows, args.csv)
    if args.window_csv:
        window_rows, models = window_comparison_rows(records, labels, args.fps)
        write_window_csv(window_rows, models, args.window_csv)


if __name__ == "__main__":
    main()

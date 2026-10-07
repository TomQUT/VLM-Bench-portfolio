"""Severity per window for the Crushing clip, one line per model (proposal Figure 2 style)."""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
MODELS = [
    ("Cosmos Reason 2 2B", "rtx3070_suite_cosmos_reason2_2b_results.json"),
    ("qwen3.5:2b", "rtx3070_suite_qwen35_2b_results.json"),
    ("qwen3.5:4b", "rtx3070_suite_qwen35_4b_results.json"),
    ("Cosmos 3 Edge", "rtx3070_suite_cosmos_edge_results.json"),
]
LEVELS = {"low": 0, "medium": 1, "high": 2, "critical": 3}
LEVEL_NAMES = ["low", "medium", "high", "critical"]


def severity_series(path):
    rows = [r for r in json.loads((ROOT / path).read_text())
            if r["prompt"] == "json" and r["video"].startswith("Crushing")]
    return [LEVELS.get((r.get("answer") or {}).get("severity")) for r in rows]


fig, ax = plt.subplots(figsize=(9, 5.4), dpi=150)
windows = list(range(1, 19))
styles = ["-o", "-s", "-^", "-D"]
for (name, path), style in zip(MODELS, styles):
    series = severity_series(path)
    xs = [w for w, v in zip(windows, series) if v is not None]
    ys = [v for v in series if v is not None]
    ax.plot(xs, ys, style, label=name, markersize=4, linewidth=1.6)
    for w, v in zip(windows, series):
        if v is None:
            ax.plot(w, -0.35, "x", color="grey", markersize=5)

ax.set_yticks(range(4))
ax.set_yticklabels(LEVEL_NAMES)
ax.set_ylim(-0.6, 3.4)
ax.set_xticks(windows)
ax.set_xlabel("Window (3 consecutive frames, stride 1; 18 windows over a 10 s clip)")
ax.set_ylabel("Reported severity (json prompt)")
ax.set_title("Reported severity per window: Crushing between truck and infrastructure\n"
             "RTX 3070, clean-state suite, severity-guide prompt (x = unparsed answer)")
ax.grid(axis="y", alpha=0.3)
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=8, ncol=4, frameon=False)
fig.tight_layout()
out = ROOT / "figures" / "severity_per_window_crushing.png"
fig.savefig(out)
print("saved", out)

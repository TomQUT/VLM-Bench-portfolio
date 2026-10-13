"""Orin power, temperature and energy per call for each model, from power.log.

Usage: python scripts/plot_power_figure.py [results folder, default data/results/orin]
"""
import pathlib
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vlm_bench.summary import load_power_log, mean_of  # noqa: E402
from vlm_bench.scoring import load_records  # noqa: E402

RESULTS_DIR = pathlib.Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "data" / "results" / "orin"
MODELS = [
    ("qwen3.5:4b", "orin-qwen35-4b"),
    ("qwen3.5:2b", "orin-qwen35-2b"),
    ("Cosmos Reason 2 2B", "orin-cosmos-reason2-2b"),
    ("Cosmos 3 Edge", "orin-cosmos-edge"),
]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
TEXT, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
SAMPLE_S = 0.5
SMOOTH_SAMPLES = 20  # 10 s rolling mean, so single calls don't hide the trend
PASSIVE_TRIP_C = 70  # this board's first passive (throttling) trip point


def power_mode():
    """Last mode recorded in power.log.info, e.g. "MAXN" or "MODE_50W"."""
    info = RESULTS_DIR / "power.log.info"
    modes = [line.split(":", 1)[1].strip() for line in info.read_text().splitlines()
             if line.startswith("NV Power Mode")] if info.exists() else []
    return modes[-1] if modes else "unknown power mode"


def rolling_mean(values, width):
    return [statistics.mean(values[max(0, i - width + 1):i + 1]) for i in range(len(values))]


def style_axis(ax):
    ax.set_facecolor(SURFACE)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_traces(power, present):
    fig, (ax_power, ax_temp) = plt.subplots(2, 1, figsize=(9, 6.4), dpi=150, sharex=True)
    fig.patch.set_facecolor(SURFACE)
    for (name, tag), color in present:
        samples = power[tag]
        minutes = [i * SAMPLE_S / 60 for i in range(len(samples))]
        watts = rolling_mean([s[0] for s in samples], SMOOTH_SAMPLES)
        temps = [s[2] for s in samples]
        ax_power.plot(minutes, watts, color=color, linewidth=2, label=name)
        ax_temp.plot(minutes, temps, color=color, linewidth=2, label=name)
        ax_power.annotate(f"{name}  {watts[-1]:.0f} W", (minutes[-1], watts[-1]), xytext=(4, 0),
                          textcoords="offset points", va="center", fontsize=8, color=TEXT)
    ax_temp.axhline(PASSIVE_TRIP_C, color=MUTED, linewidth=1, linestyle="--")
    ax_temp.annotate(f"{PASSIVE_TRIP_C} °C passive trip (throttling starts)", (0, PASSIVE_TRIP_C),
                     xytext=(2, 3), textcoords="offset points", fontsize=8, color=MUTED)
    for ax in (ax_power, ax_temp):
        style_axis(ax)
    ax_power.set_ylabel("Module power (W, 10 s mean)", color=TEXT, fontsize=9)
    ax_temp.set_ylabel("Junction temp (°C)", color=TEXT, fontsize=9)
    ax_temp.set_xlabel("Minutes into each model's run", color=TEXT, fontsize=9)
    ax_power.set_ylim(bottom=0)
    ax_temp.set_ylim(40, max(PASSIVE_TRIP_C + 8, ax_temp.get_ylim()[1]))
    ax_power.set_title(f"Jetson AGX Orin 64GB, {power_mode()}: power and temperature during each model's run\n"
                       "Module power = VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0 (excludes carrier board, fan)",
                       color=TEXT, fontsize=10, loc="left")
    ax_temp.legend(loc="lower center", bbox_to_anchor=(0.5, -0.32), ncol=4, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_energy(power, present):
    names, joules, colors = [], [], []
    for (name, tag), color in present:
        records = [r for r in load_records([RESULTS_DIR / f"{tag}.json"]) if r.get("ok")]
        avg_w = statistics.mean(s[0] for s in power[tag])
        names.append(name)
        joules.append(avg_w * mean_of(records, "wall_s"))
        colors.append(color)
    fig, ax = plt.subplots(figsize=(9, 0.6 + 0.7 * len(names)), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    positions = range(len(names))[::-1]
    ax.barh(positions, joules, color=colors, height=0.6)
    for y, value in zip(positions, joules):
        ax.annotate(f"{value:.0f} J", (value, y), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT)
    ax.set_yticks(list(positions))
    ax.set_yticklabels(names, color=TEXT, fontsize=9)
    style_axis(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Energy per call (J) = mean module power × mean call time", color=TEXT, fontsize=9)
    ax.set_title(f"Energy per hazard check, Jetson AGX Orin 64GB, {power_mode()}, window size 5",
                 color=TEXT, fontsize=10, loc="left")
    fig.tight_layout()
    return fig


power = load_power_log(str(RESULTS_DIR))
present = [(model, color) for model, color in zip(MODELS, COLORS)
           if model[1] in power and (RESULTS_DIR / f"{model[1]}.json").exists()]
if not present:
    raise SystemExit(f"No power.log samples matching result files in {RESULTS_DIR}")
(ROOT / "figures").mkdir(exist_ok=True)
tag = RESULTS_DIR.name
for fig, name in ((plot_traces(power, present), f"{tag}_power_temperature.png"),
                  (plot_energy(power, present), f"{tag}_energy_per_call.png")):
    out = ROOT / "figures" / name
    fig.savefig(out, facecolor=SURFACE)
    print("saved", out)

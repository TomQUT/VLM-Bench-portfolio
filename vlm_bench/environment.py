"""Platform detection and small OS-level helpers shared by every backend.

Three platforms are recognised: "colab" (Google Colab notebooks), "orin"
(NVIDIA Jetson/Orin boards, detected via /etc/nv_tegra_release), and
"generic" (anything else — a regular Linux dev machine, a server, etc).
Nothing in this file is model-specific; it's just "how do I run a shell
command" and "where am I running".
"""
import os
import platform
import shutil
import subprocess
import sys


def detect_platform():
    """Best-effort guess at what kind of machine this is. Always overridable
    by setting `platform: colab|orin|generic` explicitly in a config file —
    this is only used when the config says "auto"."""
    if "google.colab" in sys.modules or os.path.exists("/content"):
        return "colab"
    if os.path.exists("/etc/nv_tegra_release"):
        # Every Jetson/Tegra board (Orin, Xavier, Nano...) ships this file.
        return "orin"
    return "generic"


def run_shell(command):
    """Run a shell command, echoing it first, and raise if it fails."""
    print(f"$ {command}", flush=True)
    subprocess.run(command, shell=True, check=True)


def cpu_architecture():
    """'arm64' or 'amd64' — used to pick the right ollama download for the
    manual-install fallback (Orin is arm64, Colab/most dev machines are
    amd64). The official install.sh already does this detection itself;
    this only matters for the fallback path in ollama_backend.install()."""
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return "arm64"
    return "amd64"


def print_gpu_info():
    """Print whatever GPU info is available for this platform. Jetson boards
    don't ship `nvidia-smi`, so we fall back to just confirming it's a
    Tegra board and pointing at `tegrastats` instead of pretending there's
    no GPU."""
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        gpu_list = result.stdout.strip()
        print("GPU:", gpu_list or "NONE DETECTED — a GPU runtime/board is strongly recommended")
    elif os.path.exists("/etc/nv_tegra_release"):
        print("Jetson/Tegra board detected (no nvidia-smi here) — "
              "use `tegrastats` to watch GPU/memory usage during a run.")
    else:
        print("Could not detect a GPU (no nvidia-smi, not a Tegra board) — check manually.")

"""Platform detection and OS-level helpers shared by every backend."""
import os
import platform
import shutil
import subprocess
import sys


def detect_platform():
    """Guesses the machine type: "colab", "orin", or "generic"."""
    if "google.colab" in sys.modules or os.path.exists("/content"):
        return "colab"
    if os.path.exists("/etc/nv_tegra_release"):
        # Every Jetson/Tegra board (Orin, Xavier, Nano...) ships this file.
        return "orin"
    return "generic"


def run_shell(command):
    """Runs a shell command, echoing it first, and raises on failure."""
    print(f"$ {command}", flush=True)
    subprocess.run(command, shell=True, check=True)


def cpu_architecture():
    """Returns "arm64" or "amd64", for the ollama manual-install fallback."""
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return "arm64"
    return "amd64"


def print_gpu_info():
    """Prints available GPU info; falls back to tegrastats on Jetson."""
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        gpu_list = result.stdout.strip()
        print("GPU:", gpu_list or "NONE DETECTED — a GPU runtime/board is strongly recommended")
    elif os.path.exists("/etc/nv_tegra_release"):
        print("Jetson/Tegra board detected (no nvidia-smi here) — "
              "use `tegrastats` to watch GPU/memory usage during a run.")
    else:
        print("Could not detect a GPU (no nvidia-smi, not a Tegra board) — check manually.")

"""
<summary>
Platform detection and OS-level helpers shared by every backend.
</summary>
<remarks>
Three platforms: "colab" (Google Colab), "orin" (Jetson/Orin, detected via
/etc/nv_tegra_release), "generic" (anything else). Not model-specific.
</remarks>
"""
import os
import platform
import shutil
import subprocess
import sys


def detect_platform():
    """
    <summary>Best-effort guess at the machine type. Overridable via
    `platform: colab|orin|generic` in a config file; only used when the
    config says "auto".</summary>
    <returns>"colab", "orin", or "generic".</returns>
    """
    if "google.colab" in sys.modules or os.path.exists("/content"):
        return "colab"
    if os.path.exists("/etc/nv_tegra_release"):
        # Every Jetson/Tegra board (Orin, Xavier, Nano...) ships this file.
        return "orin"
    return "generic"


def run_shell(command):
    """
    <summary>Runs a shell command, echoing it first, and raises on failure.</summary>
    <param name="command">Shell command string to execute.</param>
    """
    print(f"$ {command}", flush=True)
    subprocess.run(command, shell=True, check=True)


def cpu_architecture():
    """
    <summary>Picks the right ollama download for the manual-install
    fallback (Orin is arm64, Colab/most dev machines are amd64). Only
    matters for that fallback path — install.sh detects this itself.</summary>
    <returns>"arm64" or "amd64".</returns>
    """
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return "arm64"
    return "amd64"


def print_gpu_info():
    """
    <summary>Prints available GPU info for this platform. Jetson boards
    don't ship nvidia-smi, so this falls back to confirming it's a Tegra
    board and pointing at tegrastats instead.</summary>
    """
    if shutil.which("nvidia-smi"):
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        gpu_list = result.stdout.strip()
        print("GPU:", gpu_list or "NONE DETECTED — a GPU runtime/board is strongly recommended")
    elif os.path.exists("/etc/nv_tegra_release"):
        print("Jetson/Tegra board detected (no nvidia-smi here) — "
              "use `tegrastats` to watch GPU/memory usage during a run.")
    else:
        print("Could not detect a GPU (no nvidia-smi, not a Tegra board) — check manually.")

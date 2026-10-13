# Mage-VL first test — Colab (T4 or better).
# Paste this ENTIRE file into one Colab cell and run it. Nothing outside
# this file is needed — no markdown, no other cells.
#
# Before running: Runtime > Change runtime type > T4 GPU.
# Assumes Auger_to_Worker_Collision.mp4 is already in
# MyDrive/vlm-bench/videos/ (it should be, from earlier Colab runs in this
# project) — edit CLIP_PATH below if it's somewhere else.
#
# Standalone exploratory test, NOT wired into the vlm_bench harness. Tests:
# does it load, does the codec video path work, how does it compare to the
# plain frame-sampling path — on the Auger_to_Worker_Collision clip, using
# the exact same XML prompt structure (role/context/task/output_format/
# severity_guide/confidence_guide) as every other model in this project,
# so it's a fair comparison, not a different question.
#
# If --video-backend codec fails but frames works, that's still a usable
# result for the report: the model itself runs, the novel codec path needs
# more investigation — not a dead end either way.

import subprocess
import time
import os

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                       "--format=csv"], capture_output=True, text=True).stdout)

from google.colab import drive
drive.mount('/content/drive')
CLIP_PATH = "/content/drive/MyDrive/vlm-bench/videos/Auger_to_Worker_Collision.mp4"
assert os.path.exists(CLIP_PATH), f"Clip not found at {CLIP_PATH} - edit CLIP_PATH above."

# python -m pip (not bare pip/!pip) everywhere below: guarantees installs
# land in the exact interpreter that later runs `python inference.py` via
# subprocess. A bare pip/python mismatch is a well-known silent-failure
# class (pip succeeds, the later `import` still fails) and matches what we
# saw on Colab: mamba_ssm appeared to install with no visible error, then
# "No module named 'mamba_ssm'" when inference.py actually ran.
get_ipython().system('python -m pip install -q -U "transformers>=5.7" accelerate opencv-python huggingface_hub')
get_ipython().system('apt-get -qq install -y ffmpeg > /dev/null')

# Required: the custom modeling code imports this directly (hard ImportError
# without it, not an optional fallback - transformers' check_imports() blocks
# loading the custom code at all otherwise, regardless of any internal
# try/except in the model's own file). Builds a CUDA extension on install,
# so this can take 20-40+ minutes on a T4 - that's normal, not a hang.
#
# mamba_ssm's setup.py needs torch already importable to detect the CUDA
# version, but pip's build isolation (default) hides already-installed
# packages from the build step - that's what "Getting requirements to build
# wheel did not run successfully" usually means here. --no-build-isolation
# fixes it, but then pip needs packaging/ninja/wheel present itself first.
get_ipython().system('python -m pip install -q packaging ninja wheel setuptools')
get_ipython().system('python -m pip install -q --no-build-isolation mamba_ssm')

# Fast, explicit check - fails in seconds instead of deep into a model-load
# subprocess each time. Run in a SEPARATE subprocess, not `import mamba_ssm`
# directly here: this notebook's kernel is long-lived (many installs/reruns
# by this point), and importing torch-dependent C extensions directly in an
# already-long-lived process risks "Only a single TORCH_LIBRARY can be used
# to register the namespace prims" if torch's native registration state is
# already touched in this process. A fresh subprocess starts clean every
# time and can't inherit that - same reason the actual inference.py calls
# below (also subprocess-based) were never at risk of this crash, only this
# convenience check was.
check = subprocess.run(["python", "-c", "import mamba_ssm; print('mamba_ssm OK:', mamba_ssm.__file__)"],
                       capture_output=True, text=True)
print(check.stdout.strip() or check.stderr.strip()[-2000:])
if check.returncode != 0:
    print("mamba_ssm import FAILED - everything below will fail the same way until this is fixed.")

# Optional, but worth having for honest timing numbers: without these,
# transformers silently falls back to slower reference PyTorch kernels for
# the model's linear-attention/SSM layers (same warnings we saw testing
# Qwen3.5-2B locally) - any speed comparison without them is measuring the
# unoptimized path, not what the architecture is actually capable of. Not
# fatal if this one fails (unlike mamba_ssm) - the model still loads without it.
get_ipython().system('python -m pip install -q causal-conv1d flash-linear-attention')

from huggingface_hub import snapshot_download
mage_vl_dir = snapshot_download("microsoft/Mage-VL")
print("model downloaded to:", mage_vl_dir)

# Exact XML prompt from vlm_bench/prompts.py's json_prompt(), frame_count=5
# to match this project's window_size=5 - verbatim, not paraphrased.
XML_PROMPT = (
    "<role>You are a safety monitoring system for an open-pit mine site.</role>\n"
    "<context>Analyse this sequence of 5 consecutive video frames "
    "(frame 1 = earliest, frame 5 = most recent).</context>\n"
    "<output_format>\n"
    "Reply with ONLY a JSON object, no other text, matching exactly this schema:\n"
    '{"hazard_present": true|false, '
    '"hazard_probability": <float 0.0-1.0>, '
    '"hazard_type": "<one of: struck_by, caught_in_between, proximity_to_plant, '
    'fall_from_height, ppe_violation, vehicle_collision, none>", '
    '"persons_at_risk": <integer>, '
    '"equipment_involved": "<short description>", '
    '"trend": "<escalating|stable|de-escalating|unclear>", '
    '"severity": "<low|medium|high|critical>", '
    '"rationale": "<one sentence citing what changes across the frames>"}\n'
    "</output_format>\n"
    "<severity_guide>\n"
    "high: a worker is within reach of moving or rotating machinery and the distance is closing.\n"
    "critical: a worker is between machinery and a fixed structure, or is being struck or pinned, "
    "or contact is imminent.\n"
    "medium: a worker is near active machinery with no closing motion.\n"
    "low: no hazard.\n"
    "</severity_guide>\n"
    "<confidence_guide>\n"
    "hazard_probability is YOUR OWN calibrated estimate that hazard_present is true, not a "
    "restatement of hazard_present as 0.0 or 1.0. 0.5 means genuinely unsure; use the full "
    "range. It should agree with hazard_present (>=0.5 when true, <0.5 when false) but reflect "
    "how confident you actually are: a clear-cut case should be near 0.0 or 1.0, an ambiguous "
    "one nearer 0.5.\n"
    "</confidence_guide>"
)


# --num-frames means something different per backend, confirmed by reading
# inference.py directly (not guessed): for "frames" it's just how many
# frames to sample (no constraint). For "codec" it becomes CodecConfig's
# target_canvas directly - {"target_canvas": args.num_frames, ...} - and
# must be divisible by images_per_group (class default 4, not overridden
# here). 5 % 4 != 0, which is exactly the "must be divisible by
# images_per_group" crash we hit. 4 is the closest valid value to our
# window_size=5 methodology - not a perfect match, forced by the model's
# own architecture, not a free choice.
def run_inference(video_backend, num_frames, codec_engine=None):
    cmd = ["python", "inference.py", "--mode", "offline",
           "--video", CLIP_PATH, "--num-frames", str(num_frames),
           "--video-backend", video_backend, "--question", XML_PROMPT]
    if codec_engine:
        cmd += ["--codec-engine", codec_engine]
    start = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=mage_vl_dir)
    wall_s = time.time() - start
    print(f"\n{'='*70}\nbackend={video_backend} num_frames={num_frames} "
          f"codec_engine={codec_engine}  wall_s={wall_s:.1f}\n{'='*70}")
    print(result.stdout[-3000:])
    if result.returncode != 0:
        print("STDERR:\n", result.stderr[-3000:])
    return wall_s, result


print("\n### Frames backend (baseline, like the images/video modes already tested) ###")
frames_wall_s, frames_result = run_inference("frames", num_frames=5)

print("\n### Codec backend (the actually novel neural-codec path) ###")
codec_wall_s, codec_result = run_inference("codec", num_frames=4, codec_engine="neural")

faster_or_slower = "faster" if codec_wall_s < frames_wall_s else "slower"
pct = (frames_wall_s - codec_wall_s) / frames_wall_s * 100
print(f"\n### Summary: frames={frames_wall_s:.1f}s  codec={codec_wall_s:.1f}s ({pct:.0f}% {faster_or_slower}) ###")

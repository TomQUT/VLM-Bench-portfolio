# Mage-VL first test — Kaggle (GPU T4 x2 accelerator).
# Paste this ENTIRE file into one Kaggle notebook cell and run it.
#
# Kaggle differs from the Colab version of this script in two ways that
# actually matter, not just the file path:
#
# 1. No Google Drive mount on Kaggle. The clip has to get onto the Kaggle
#    runtime a different way: upload it as a Kaggle Dataset first.
#      - On kaggle.com: "Add Data" (right sidebar of this notebook) >
#        "New Dataset" > upload Auger_to_Worker_Collision.mp4 from your
#        machine > create it (any name, e.g. "vlm-bench-clips") > attach it
#        to this notebook.
#      - Once attached, it appears under /kaggle/input/<dataset-slug>/ —
#        set CLIP_PATH below to match (the slug is whatever you named the
#        dataset, lowercased with hyphens).
#    There's no Colab-style files.upload() widget on Kaggle notebooks, so
#    this upload-as-dataset step can't be skipped or scripted around.
#
# 2. Internet access is OFF by default on Kaggle notebooks (it's meant for
#    competitions where that's required). This script needs it (pip
#    installs, Hugging Face download) — enable it under the notebook's
#    Settings panel (right sidebar) > Internet > On, BEFORE running this.
#    Without it, the pip installs below fail with a connection error that
#    has nothing to do with the packages themselves.
#
# GPU: Settings > Accelerator > GPU T4 x2. Two T4s (15GB each) is more than
# Mage-VL needs (its ~10GB BF16 weights fit on one), so this isn't required
# for the model to fit — it's just what's available. device_map="auto"
# (inside inference.py) will use one GPU unless the model is big enough to
# need sharding, which this one isn't.
#
# Everything below this point (installs, XML prompt, inference calls) is
# identical to the Colab version — those parts aren't platform-specific.

import subprocess
import time
import os

print(subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.free",
                       "--format=csv"], capture_output=True, text=True).stdout)

# EDIT THIS to match your attached dataset's slug (see note 1 above).
CLIP_PATH = "/kaggle/input/vlm-bench-clips/Auger_to_Worker_Collision.mp4"
assert os.path.exists(CLIP_PATH), (
    f"Clip not found at {CLIP_PATH} - attach your dataset via 'Add Data' "
    f"in the right sidebar first, then fix this path to match its slug. "
    f"Run !ls /kaggle/input/ to see what's actually attached."
)

# python -m pip (not bare pip/!pip) everywhere below: guarantees installs
# land in the exact interpreter that later runs `python inference.py` via
# subprocess. A bare pip/python mismatch is a well-known silent-failure
# class (pip succeeds, the later `import` still fails).
get_ipython().system('python -m pip install -q -U "transformers>=5.7" accelerate opencv-python huggingface_hub')
get_ipython().system('apt-get -qq install -y ffmpeg > /dev/null')

# Required: the custom modeling code imports this directly (hard ImportError
# without it, not an optional fallback - transformers' check_imports() blocks
# loading the custom code at all otherwise). Builds a CUDA extension on
# install, so this can take 20-40+ minutes - that's normal, not a hang.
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
    print("Everything below will fail the same way until this is fixed.")

# Optional, but worth having for honest timing numbers: without these,
# transformers silently falls back to slower reference PyTorch kernels for
# the model's linear-attention/SSM layers - any speed comparison without
# them is measuring the unoptimized path, not what the architecture can do.
# Not fatal if this fails (unlike mamba_ssm) - the model still loads without it.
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
# inference.py directly: for "frames" it's just how many frames to sample
# (no constraint). For "codec" it becomes CodecConfig's target_canvas
# directly and must be divisible by images_per_group (class default 4).
# 5 % 4 != 0 - that's the "must be divisible by images_per_group" crash.
# 4 is the closest valid value to our window_size=5 methodology - not a
# perfect match, forced by the model's own architecture, not a free choice.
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

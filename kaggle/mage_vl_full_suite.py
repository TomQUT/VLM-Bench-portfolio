# Mage-VL FULL SUITE - Kaggle (GPU T4 x2; one T4 is enough). Paste this
# ENTIRE file into one notebook cell.
#
# BEFORE RUNNING (Kaggle-specific):
#   - Settings > Internet > On (off by default; pip/HF downloads fail without it).
#   - Settings > Accelerator > GPU T4 x2.
#   - The 3 clips must be attached as a Kaggle Dataset ("Add Data" > upload).
#     You don't need to edit any path: the script searches /kaggle/input for
#     the three filenames itself and tells you which one is missing.
#   - Use the SAME session where mamba_ssm already built if it's still alive;
#     a fresh session means another 20-40 min compile.
#
# Loads the model ONCE (unlike the smoke test, which reloaded per call -
# that's what made it slow). Trims 16 per-window sub-clips per source
# video via ffmpeg (matching this project's window_size=5, fps=2, stride=1
# convention exactly), then runs both prompts x both backends x all
# windows x all 3 clips = 192 calls, saving results incrementally so a
# disconnect doesn't lose progress. Output is in the exact JSON record
# format vlm_bench.scoring expects, so it can be scored the same way as
# every other model in this project.
#

import argparse
import json
import os
import subprocess
import time

CLIPS = ["Auger_to_Worker_Collision.mp4", "Crushing_Between_Truck_and_Infrastructure.mp4",
         "Edge_and_Rollover_Hazard__.mp4"]

# No Drive on Kaggle: find each clip wherever the attached dataset put it.
clip_paths = {}
for root, _dirs, files in os.walk("/kaggle/input"):
    for name in files:
        if name in CLIPS and name not in clip_paths:
            clip_paths[name] = os.path.join(root, name)
missing = [c for c in CLIPS if c not in clip_paths]
assert not missing, (f"Not found under /kaggle/input: {missing}. Upload them as a Kaggle "
                     f"Dataset and attach it ('Add Data' in the right sidebar).")
print("clips:", clip_paths)

WORK = "/kaggle/working"
WINDOWS_DIR = f"{WORK}/mage_vl_windows"
RESULTS_PATH = f"{WORK}/mage_vl_full_suite.json"  # download from the Output panel when done
os.makedirs(WINDOWS_DIR, exist_ok=True)
os.makedirs(os.path.dirname(RESULTS_PATH), exist_ok=True)

FPS = 2.0
WINDOW_SIZE = 5
N_WINDOWS = 16  # 20 frames, window_size=5, stride=1 -> 16 windows

# python -m pip (not bare pip): guarantees installs land in the same
# interpreter that runs this script (a bare pip/python mismatch is a
# known silent-failure class we hit earlier).
get_ipython().system('python -m pip install -q -U "transformers>=5.7" accelerate opencv-python huggingface_hub')
get_ipython().system('apt-get -qq install -y ffmpeg > /dev/null')
get_ipython().system('python -m pip install -q packaging ninja wheel setuptools')
get_ipython().system('python -m pip install -q --no-build-isolation mamba_ssm')
get_ipython().system('python -m pip install -q causal-conv1d flash-linear-attention')  # optional, ok if this fails

# Subprocess, not a direct `import mamba_ssm` here - avoids the
# TORCH_LIBRARY double-registration crash from a long-lived kernel.
check = subprocess.run(["python", "-c", "import mamba_ssm; print('mamba_ssm OK:', mamba_ssm.__file__)"],
                       capture_output=True, text=True)
print(check.stdout.strip() or check.stderr.strip()[-2000:])
if check.returncode != 0:
    raise SystemExit("mamba_ssm import failed - fix this before continuing, everything below needs it.")

# ============================================================
# Step 1: trim 16 per-window sub-clips per source video.
# Window k (1-indexed) covers source frames k..k+4 at fps=2 ->
# start = (k-1)/fps seconds, duration = (window_size-1)/fps = 2.0s.
# Frame-accurate seek
# (-ss after -i) since clips are short - speed doesn't matter here.
# ============================================================
print("\n=== Trimming per-window sub-clips ===")
window_paths = {}  # (clip, window_idx) -> path
for clip in CLIPS:
    src = clip_paths[clip]
    stem = os.path.splitext(clip)[0]
    for k in range(1, N_WINDOWS + 1):
        start_s = (k - 1) / FPS
        duration_s = WINDOW_SIZE / FPS - 1 / FPS  # = (window_size-1)/fps = 2.0s
        out_path = os.path.join(WINDOWS_DIR, f"{stem}_w{k:02d}.mp4")
        if not os.path.exists(out_path):
            subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                 "-ss", str(start_s), "-t", str(duration_s),
                 "-c:v", "libx264", "-qp", "0", out_path],
                check=True,
            )
        window_paths[(clip, k)] = out_path
print(f"{len(window_paths)} window sub-clips ready in {WINDOWS_DIR}")

# ============================================================
# Step 2: load model + processor ONCE.
# ============================================================
print("\n=== Loading Mage-VL (once) ===")
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from huggingface_hub import snapshot_download

MODEL_ID = "microsoft/Mage-VL"
MODEL_PATH = snapshot_download(MODEL_ID)  # local dir, needed for the codec backend's neural_codec assets
processor = AutoProcessor.from_pretrained(MODEL_PATH, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, trust_remote_code=True, torch_dtype="auto", device_map="auto",
).eval()
print("Loaded.")

# ============================================================
# Step 3: the XML prompts, verbatim from vlm_bench/prompts.py, frame_count=5.
# ============================================================
JSON_PROMPT = (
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
OPEN_PROMPT = (
    "<role>You are a safety monitoring system for an open-pit mine site.</role>\n"
    "<context>You are shown 5 consecutive video frames in chronological "
    "order (frame 1 = earliest, frame 5 = most recent), taken a fraction "
    "of a second apart from a fixed camera. Treat them as a short motion sequence, "
    "not independent images.</context>\n"
    "<task>\n"
    "1. Is there a safety hazard present or developing across this sequence? Yes or no.\n"
    "2. If yes, what specific hazard, who is at risk, and how is it changing across the "
    "frames (e.g. closing distance, worsening, about to make contact)?\n"
    "3. How urgent is it?\n"
    "</task>\n"
    "<instructions>Be concise and cite what changes between frames, not just what's "
    "visible in one frame.</instructions>"
)
PROMPTS = [("json", JSON_PROMPT), ("open", OPEN_PROMPT)]

# ============================================================
# Step 4: sample_video helper, verbatim from inference.py, written as an
# importable module (not redefined every call) and imported BEFORE
# run_one below needs it.
# ============================================================
with open(f"{WORK}/inference_helpers.py", "w") as f:
    f.write('''
def sample_video(video, num_frames):
    import cv2
    import numpy as np
    from PIL import Image
    capture = cv2.VideoCapture(video)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise ValueError(f"Could not read video: {video}")
    indices = np.linspace(0, frame_count - 1, min(num_frames, frame_count), dtype=int)
    frames = []
    for index in indices:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if not ok:
            capture.release()
            raise ValueError(f"Could not decode frame {index} from: {video}")
        frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    capture.release()
    return frames
''')
import sys
sys.path.insert(0, WORK)
from inference_helpers import sample_video

# ============================================================
# Step 5: parse_json_answer, verbatim from vlm_bench/answers.py.
# ============================================================
def parse_json_answer(response):
    text = response.split("</think>")[-1].strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


# ============================================================
# Step 6: one call, model/processor already loaded (the actual fix vs.
# the smoke test - no from_pretrained in here).
# ============================================================
def run_one(video_path, question, video_backend, num_frames):
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": question}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    if video_backend == "codec":
        codec_config = {
            "engine": "dcvc-rt",
            "target_canvas": num_frames,
            "patch": 16,
            "dcvc": {"pkg_dir": os.path.join(MODEL_PATH, "neural_codec"), "device": str(model.device)},
        }
        inputs = processor(text=[text], videos=[video_path], video_backend="codec",
                           max_pixels=150000, codec_config=codec_config,
                           return_tensors="pt", padding=True)
    else:
        inputs = processor(text=[text], videos=[sample_video(video_path, num_frames)],
                           return_tensors="pt", padding=True)

    inputs = {k: (v.to(model.device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(model.dtype)

    start = time.time()
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    wall_s = time.time() - start

    answer_text = processor.tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True
    ).strip()
    gen_tokens = int(output.shape[1] - inputs["input_ids"].shape[1])
    return answer_text, wall_s, gen_tokens


# ============================================================
# Step 7: the full loop. Saves after every call (same pattern as the
# rest of this project's runner) so a disconnect loses at most one call.
# ============================================================
results = []
if os.path.exists(RESULTS_PATH):
    results = json.load(open(RESULTS_PATH))
    print(f"Resuming: {len(results)} results already saved.")
done_keys = {(r["video"], r["window"][0], r["prompt"], r["backend"]) for r in results}

total_calls = len(CLIPS) * N_WINDOWS * len(PROMPTS) * 2  # 2 backends
call_num = len(results)

for backend, num_frames in (("frames", 5), ("codec", 4)):
    for clip in CLIPS:
        for k in range(1, N_WINDOWS + 1):
            window_frames = [f"frame-{i:04d}.png" for i in range(k, k + WINDOW_SIZE)]
            for prompt_name, prompt_text in PROMPTS:
                key = (clip, window_frames[0], prompt_name, backend)
                if key in done_keys:
                    continue
                call_num += 1
                video_path = window_paths[(clip, k)]
                try:
                    response, wall_s, gen_tokens = run_one(video_path, prompt_text, backend, num_frames)
                    answer = parse_json_answer(response) if prompt_name == "json" else None
                    record = {
                        "model": f"microsoft/Mage-VL ({backend})", "backend": backend,
                        "prompt": prompt_name, "video": clip, "window": window_frames,
                        "response": response, "answer": answer, "wall_s": round(wall_s, 2),
                        "gen_tokens": gen_tokens, "ok": True,
                    }
                    print(f"[{call_num}/{total_calls}] {backend:6s} {prompt_name:4s} {clip[:30]:30s} "
                          f"w{k:02d}  {wall_s:6.1f}s  {gen_tokens:4d}tok")
                except Exception as e:
                    record = {"model": f"microsoft/Mage-VL ({backend})", "backend": backend,
                              "prompt": prompt_name, "video": clip, "window": window_frames,
                              "ok": False, "error": str(e)}
                    print(f"[{call_num}/{total_calls}] {backend:6s} {prompt_name:4s} {clip[:30]:30s} "
                          f"w{k:02d}  ERROR {e}")
                results.append(record)
                json.dump(results, open(RESULTS_PATH, "w"))

print(f"\nDONE. {len(results)} results -> {RESULTS_PATH}")

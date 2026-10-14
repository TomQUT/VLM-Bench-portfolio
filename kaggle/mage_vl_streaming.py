import json
import os
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from huggingface_hub import snapshot_download

# ============================================================
# 1. Verify mamba_ssm is ready
# ============================================================
check = subprocess.run(
    ["python", "-c", "import mamba_ssm; print('mamba_ssm READY:', mamba_ssm.__file__)"],
    capture_output=True, text=True
)
print(check.stdout or check.stderr)
assert check.returncode == 0, "mamba_ssm import failed."

# ============================================================
# 2. Copy clips from read-only /kaggle/input to writable /kaggle/working/videos
# ============================================================
TARGET_CLIPS = [
    "Auger_to_Worker_Collision.mp4",
    "Crushing_Between_Truck_and_Infrastructure.mp4",
    "Edge_and_Rollover_Hazard__.mp4",
]

WRITABLE_VIDEO_DIR = Path("/kaggle/working/videos")
WRITABLE_VIDEO_DIR.mkdir(parents=True, exist_ok=True)

all_input_mp4s = list(Path("/kaggle/input").rglob("*.mp4"))
clip_paths = {}

for target in TARGET_CLIPS:
    target_clean = Path(target).name.lower()
    for p in all_input_mp4s:
        if target_clean in p.name.lower() or p.name.lower() in target_clean:
            dst = WRITABLE_VIDEO_DIR / target
            if not dst.exists():
                shutil.copy2(p, dst)
            clip_paths[target] = str(dst)
            break

missing = set(TARGET_CLIPS) - set(clip_paths)
assert not missing, f"Missing clips: {missing}"

print("Writable clip paths:")
for name, path in clip_paths.items():
    print(f"  {name} -> {path}")

# ============================================================
# 3. Ensure Mage-VL checkpoint & repo are ready
# ============================================================
MODEL_PATH = snapshot_download("microsoft/Mage-VL")
MAGE_REPO = Path("/kaggle/working/Mage")
if not MAGE_REPO.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/microsoft/Mage.git", str(MAGE_REPO)], check=True)

STREAM_SCRIPT = MAGE_REPO / "mage_vl" / "inference_streaming.py"

# ============================================================
# 4. Patch a copy of the streaming script
#    - frame-accurate segment cuts (-c copy snapped every cut back to t=0 -> OOM)
#    - our XML JSON prompt instead of "describe the video"
#    - one RESULT json line per segment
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

import urllib.request
UPSTREAM_URL = ("https://raw.githubusercontent.com/microsoft/Mage/"
                "ef932e2cc3e94bb026d937a6cffae65492adc0fb/mage_vl/inference_streaming.py")
src = urllib.request.urlopen(UPSTREAM_URL).read().decode()
patches = [
    ('USER_PROMPT = "Please describe the video content in detail based on the provided information."',
     f"USER_PROMPT = {JSON_PROMPT!r}\n"
     'MAX_PIXELS = int(os.environ.get("MAGE_MAX_PIXELS", "150000"))\n'
     'FORCE_GENERATE = os.environ.get("MAGE_FORCE_GENERATE") == "1"'),
    ('            codec_config={"patch": 16, "max_pixels": 150000},\n'
     '            max_pixels=150000,\n',
     '            codec_config={"patch": 16, "max_pixels": MAX_PIXELS},\n'
     '            max_pixels=MAX_PIXELS,\n'),
    ('            "-ss", f"{max(0.0, start):.3f}",\n'
     '            "-t", f"{duration:.3f}",\n'
     '            "-i", str(src_video),\n'
     '            "-c", "copy",\n'
     '            "-avoid_negative_ts", "make_zero",\n',
     '            "-i", str(src_video),\n'
     '            "-ss", f"{max(0.0, start):.3f}",\n'
     '            "-t", f"{duration:.3f}",\n'
     '            "-an", "-c:v", "libx264", "-qp", "0",\n'),
    ('    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()',
     '    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip(), int(new_tokens.shape[0])'),
    ('''        if probability < args.gate_threshold:
            print(f"[t={start:.1f}-{end:.1f}s] gate=silence (p={probability:.2f})")
            continue
        try:
            text = generate_current_segment(model, processor, inputs, args.max_new_tokens)
        except Exception as error:
            text = f"(generate failed: {error})"
        print(f"[t={start:.1f}-{end:.1f}s] gate=response (p={probability:.2f}) -> {text}")''',
     '''        import json, time
        rec = {"t": [round(start, 3), round(end, 3)], "gate_p": round(probability, 4),
               "gate_fired": probability >= args.gate_threshold,
               "canvases": int(inputs["image_grid_thw"][:, 0].sum()),
               "prompt_tokens": int(inputs["input_ids"].shape[1])}
        if not rec["gate_fired"] and not FORCE_GENERATE:
            print(f"[t={start:.1f}-{end:.1f}s] gate=silence (p={probability:.2f})")
        else:
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize(); t0 = time.time()
            try:
                text, rec["gen_tokens"] = generate_current_segment(model, processor, inputs, args.max_new_tokens)
                rec["ok"] = True
            except Exception as error:
                text, rec["ok"] = f"(generate failed: {error})", False
            torch.cuda.synchronize()
            rec.update(response=text, wall_s=round(time.time() - t0, 2),
                       peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            print(f"[t={start:.1f}-{end:.1f}s] gate=response (p={probability:.2f}) {rec['wall_s']}s -> {text}")
        print("RESULT " + json.dumps(rec), flush=True)'''),
]
for old, new in patches:
    assert old in src, f"Upstream script changed, patch not found:\n{old[:80]}"
    src = src.replace(old, new)
PATCHED_SCRIPT = MAGE_REPO / "mage_vl" / "inference_streaming_json.py"
PATCHED_SCRIPT.write_text(src)

# ============================================================
# 5. Stream each full clip, one clip per GPU at a time
# ============================================================
def parse_json_answer(response):
    text = response.split("</think>")[-1].strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None


# (segment_sec, max_pixels). Cheapest first; 4s @ 300k may OOM on a T4 (fine on the Orin).
CONFIGS = [(2, 150000), (2, 300000), (4, 150000), (4, 300000)]
RESULTS_PATH = "/kaggle/working/mage_vl_sweep.json"

results = json.load(open(RESULTS_PATH)) if os.path.exists(RESULTS_PATH) else []
lock = threading.Lock()


def model_name(seg, mp):
    return f"microsoft/Mage-VL (codec {seg}s {mp // 1000}k)"


def stream_clip(clip_name, path, gpu, seg, mp):
    tag = f"gpu{gpu} {seg}s/{mp // 1000}k {clip_name[:20]}"
    cache = WRITABLE_VIDEO_DIR / f".cache_{Path(clip_name).stem}_{seg}s_{mp}"
    shutil.rmtree(cache / "codec", ignore_errors=True)

    print(f"\n{'='*75}\nSTREAMING FULL CLIP: {clip_name} on GPU {gpu} ({seg}s, {mp} px)\n{'='*75}", flush=True)
    cmd = [
        "python", "-u", str(PATCHED_SCRIPT),
        "--checkpoint", MODEL_PATH,
        "--video", path,
        "--video_backend", "codec",
        "--segment_sec", str(seg),
        "--gate_threshold", "0.4",
        "--max_new_tokens", "512",
        "--attn_impl", "sdpa",
    ]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu),
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "STREAMMIND_CLIP_CACHE": str(cache / "clips"),
           "ONLINE_CODEC_CACHE_DIR": str(cache / "codec"),
           "MAGE_MAX_PIXELS": str(mp),
           "MAGE_FORCE_GENERATE": "1"}
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    # Automatically answer 'y' if transformers prompts to trust custom processor code
    proc.stdin.write("y\ny\ny\n")
    proc.stdin.close()

    clip_results = []
    for line in proc.stdout:
        if line.startswith("RESULT "):
            rec = json.loads(line[len("RESULT "):])
            k = int(round(rec["t"][0] * 2)) + 1
            n = int(round((rec["t"][1] - rec["t"][0]) * 2)) + 1
            clip_results.append({
                "model": model_name(seg, mp), "prompt": "json", "video": clip_name,
                "window": [f"frame-{i:04d}.png" for i in range(k, k + n)],
                "segment_sec": seg, "max_pixels": mp,
                "answer": parse_json_answer(rec["response"]) if rec.get("ok") else None,
                **rec,
            })
        elif "warn" not in line.lower():
            print(f"[{tag}] {line}", end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        print(f"[{tag}] process exited with code {proc.returncode} (likely OOM) - no results saved for this clip")
        return
    with lock:
        results.extend(clip_results)
        json.dump(results, open(RESULTS_PATH, "w"), indent=1)


done = {(r["model"], r["video"]) for r in results}
jobs = queue.Queue()
for seg, mp in CONFIGS:
    for clip_name in TARGET_CLIPS:
        if (model_name(seg, mp), clip_name) not in done:
            jobs.put((clip_name, seg, mp))
print(f"{jobs.qsize()} clip runs to do ({len(done)} already saved)")


def run_gpu(gpu):
    while True:
        try:
            clip_name, seg, mp = jobs.get_nowait()
        except queue.Empty:
            return
        stream_clip(clip_name, clip_paths[clip_name], gpu, seg, mp)


threads = [threading.Thread(target=run_gpu, args=(g,)) for g in range(2)]
for t in threads:
    t.start()
for t in threads:
    t.join()

print(f"\nSweep completed. {len(results)} segments -> {RESULTS_PATH}")

# Mage-VL STREAMING PIPELINE - Kaggle (GPU T4 x2). Paste this ENTIRE file
# into one notebook cell, in the session where mamba_ssm already imports.
#
# Mage-VL as the whole pipeline, not a slotted-in reasoner: each clip is
# split into non-overlapping 2s segments, fed through the native codec
# encoder, the StreamMind gate scores the causal segment stream (= the
# trigger stage), then the reasoner answers our XML prompts per segment.
# Same design as microsoft/Mage mage_vl/inference_streaming.py, with these
# fixes:
#
#   1. Segment cuts are frame-accurate. Upstream cuts with
#      `ffmpeg -ss <t> -i src -c copy`, which snaps back to the previous
#      keyframe. In the first Kaggle run the "2s" segments had 50, 98, 146, 194
#      and 240 frames: every segment was really 0..t+2s of the clip, so
#      memory grew until CUDA OOM at t=4s. Re-encoding (-ss after -i) gives
#      true 2s segments (~49 frames at 24fps).
#   2. The prompt is our XML json_prompt / open_prompt (vlm_bench/prompts.py,
#      frame_count=5: a 2s segment spans the same 2s as a window_size=5,
#      fps=2 window), not upstream's "describe the video". max_new_tokens is
#      512, not 80, so the JSON isn't cut off.
#   3. Both T4s are used: one worker process per GPU, clips split between
#      them. (A model split across both cards wouldn't help: a single
#      activation allocation still has to fit on one card.)
#
# The gate fires or stays silent per segment, but BOTH prompts run on EVERY
# segment anyway, so the gate (trigger) and the reasoner can be scored
# separately. gate_fired is stored on each record.
#
# Output: /kaggle/working/mage_vl_streaming.json, in the record format
# vlm_bench.scoring reads (score with --fps 2). Resumable: rerun the cell
# and finished clips are skipped.

import json
import os
import subprocess
import sys
import threading

CLIPS = ["Auger_to_Worker_Collision.mp4", "Crushing_Between_Truck_and_Infrastructure.mp4",
         "Edge_and_Rollover_Hazard__.mp4"]
SEGMENT_SEC = 2.0
GATE_THRESHOLD = 0.4
MAX_NEW_TOKENS = 512

WORK = "/kaggle/working"
OUT_DIR = f"{WORK}/mage_stream"          # one JSON per clip (resume unit)
SEG_DIR = f"{WORK}/mage_stream_segments"  # frame-accurate segment cuts
RESULTS_PATH = f"{WORK}/mage_vl_streaming.json"
WORKER_PATH = f"{WORK}/mage_stream_worker.py"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(SEG_DIR, exist_ok=True)

clip_paths = {}
for root, _dirs, files in os.walk("/kaggle/input"):
    for name in files:
        if name in CLIPS and name not in clip_paths:
            clip_paths[name] = os.path.join(root, name)
missing = [c for c in CLIPS if c not in clip_paths]
assert not missing, f"Not found under /kaggle/input: {missing}"

check = subprocess.run([sys.executable, "-c", "import mamba_ssm, cv2"], capture_output=True, text=True)
if check.returncode != 0:
    print(check.stderr[-2000:])
    raise SystemExit("mamba_ssm / cv2 import failed in a subprocess - fix that first.")

WORKER_SOURCE = r'''
import json, os, subprocess, sys, time
import cv2
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from huggingface_hub import snapshot_download

cfg = json.loads(sys.argv[1])
SEGMENT_SEC, GATE_THRESHOLD, MAX_NEW_TOKENS = cfg["segment_sec"], cfg["gate_threshold"], cfg["max_new_tokens"]
FPS = 2.0  # project frame-naming convention: frame n is at (n-1)/2 s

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


def frame_count(path):
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return n


def cut_segment(src, start, duration, out_path):
    # -ss AFTER -i + re-encode = frame-accurate (the upstream -c copy cut is not).
    if not (os.path.exists(out_path) and os.path.getsize(out_path) > 0):
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                        "-ss", f"{start:.3f}", "-t", f"{duration:.3f}",
                        "-an", "-c:v", "libx264", "-qp", "0", out_path], check=True)
    return out_path


def build_inputs(processor, seg_path, prompt_text):
    messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt_text}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    # Same codec settings as upstream inference_streaming.py.
    return processor(text=[text], videos=[seg_path], video_backend="codec",
                     codec_config={"patch": 16, "max_pixels": 150000}, max_pixels=150000,
                     return_tensors="pt", padding=False)


def to_device(inputs, dtype):
    return {k: (v.to(device="cuda", dtype=dtype) if k == "pixel_values" else v.to("cuda"))
            for k, v in inputs.items()}


model_path = snapshot_download("microsoft/Mage-VL")
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_path, trust_remote_code=True, dtype=torch.bfloat16,
                                             attn_implementation="sdpa").to("cuda").eval()
gpu = torch.cuda.get_device_name(0)
print(f"loaded on {gpu}", flush=True)

for clip, src in cfg["clips"]:
    out_path = os.path.join(cfg["out_dir"], os.path.splitext(clip)[0] + ".json")
    if os.path.exists(out_path):
        print(f"{clip}: already done, skipping", flush=True)
        continue
    cap = cv2.VideoCapture(src)
    duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    segments = []
    start = 0.0
    while start + 1e-6 < duration:
        end = min(duration, start + SEGMENT_SEC)
        seg_path = cut_segment(src, start, end - start, os.path.join(
            cfg["seg_dir"], f"{os.path.splitext(clip)[0]}__{int(start*100):05d}_{int(end*100):05d}.mp4"))
        segments.append({"start": start, "end": end, "path": seg_path, "n_frames": frame_count(seg_path)})
        start = end
    print(f"{clip}: {len(segments)} segments, frames per segment = {[s['n_frames'] for s in segments]}",
          flush=True)

    # --- Trigger stage: StreamMind gate over the causal segment stream, one forward. ---
    gate_segs = []
    for s in segments:
        inp = to_device(build_inputs(processor, s["path"], JSON_PROMPT), model.dtype)
        gate_segs.append({k: inp[k] for k in ("pixel_values", "image_grid_thw", "patch_positions") if k in inp})
        s["canvases"] = int(inp["image_grid_thw"][:, 0].sum())
    torch.cuda.synchronize(); t0 = time.time()
    with torch.inference_mode():
        logits = model.streammind_gate_forward_segments(gate_segs)[0]
    torch.cuda.synchronize(); gate_wall_s = time.time() - t0
    lengths = [int(g["image_grid_thw"][:, 0].sum()) for g in gate_segs]
    boundaries = torch.tensor(lengths, device=logits.device).cumsum(0) - 1
    gate_p = torch.softmax(logits[boundaries].float(), dim=-1)[:, 1].tolist()
    del gate_segs, logits
    torch.cuda.empty_cache()

    # --- Reasoning stage: both prompts on every segment (gate decision recorded, not enforced). ---
    records = []
    for i, s in enumerate(segments):
        k = int(round(s["start"] * FPS)) + 1
        window = [f"frame-{n:04d}.png" for n in range(k, k + 5)]
        for prompt_name, prompt_text in PROMPTS:
            base = {"model": "microsoft/Mage-VL (streaming codec)", "backend": "codec-streaming",
                    "prompt": prompt_name, "video": clip, "window": window,
                    "segment_s": [round(s["start"], 3), round(s["end"], 3)],
                    "segment_frames": s["n_frames"], "canvases": s["canvases"],
                    "gate_p": round(gate_p[i], 4), "gate_fired": gate_p[i] >= GATE_THRESHOLD,
                    "gate_threshold": GATE_THRESHOLD, "gate_wall_s_clip": round(gate_wall_s, 2),
                    "gpu": gpu}
            try:
                inp = to_device(build_inputs(processor, s["path"], prompt_text), model.dtype)
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize(); t0 = time.time()
                with torch.inference_mode():
                    out = model.generate(**inp, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                torch.cuda.synchronize(); wall_s = time.time() - t0
                prompt_tokens = int(inp["input_ids"].shape[1])
                response = processor.tokenizer.decode(out[0, prompt_tokens:], skip_special_tokens=True).strip()
                gen_tokens = int(out.shape[1] - prompt_tokens)
                rec = {**base, "response": response,
                       "answer": parse_json_answer(response) if prompt_name == "json" else None,
                       "wall_s": round(wall_s, 2), "gen_tokens": gen_tokens, "prompt_tokens": prompt_tokens,
                       "hit_token_cap": gen_tokens >= MAX_NEW_TOKENS,
                       "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2), "ok": True}
                del inp, out
                print(f"{clip[:28]:28s} t={s['start']:4.1f}-{s['end']:4.1f}s gate={gate_p[i]:.2f} "
                      f"{prompt_name:4s} {wall_s:6.1f}s {gen_tokens:4d}tok -> {response[:120]!r}", flush=True)
            except Exception as e:
                rec = {**base, "ok": False, "error": str(e)[:500]}
                print(f"{clip[:28]:28s} t={s['start']:4.1f}s {prompt_name} ERROR {str(e)[:200]}", flush=True)
            torch.cuda.empty_cache()
            records.append(rec)
    json.dump(records, open(out_path, "w"), indent=1)
    print(f"{clip}: saved {len(records)} records -> {out_path}", flush=True)
'''
with open(WORKER_PATH, "w") as f:
    f.write(WORKER_SOURCE)

# Split clips across the GPUs (2 T4s -> 2 workers; 1 GPU -> 1 worker).
import torch
n_gpus = max(1, torch.cuda.device_count())
assignments = [[] for _ in range(n_gpus)]
for i, clip in enumerate(CLIPS):
    assignments[i % n_gpus].append([clip, clip_paths[clip]])
print(f"{n_gpus} GPU(s): {[[c for c, _ in a] for a in assignments]}")


def run_worker(gpu_index, clips):
    cfg = {"clips": clips, "out_dir": OUT_DIR, "seg_dir": SEG_DIR, "segment_sec": SEGMENT_SEC,
           "gate_threshold": GATE_THRESHOLD, "max_new_tokens": MAX_NEW_TOKENS}
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu_index),
           "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
           "ONLINE_CODEC_CACHE_DIR": f"{WORK}/.codec_cache_gpu{gpu_index}"}
    proc = subprocess.Popen([sys.executable, "-u", WORKER_PATH, json.dumps(cfg)], env=env,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, bufsize=1)
    proc.stdin.write("y\n" * 10)  # answers any trust_remote_code prompt
    proc.stdin.close()
    for line in proc.stdout:
        if "Warning" in line or "warnings.warn" in line or "_maybe_warn_short_video" in line:
            continue
        print(f"[gpu{gpu_index}] {line}", end="", flush=True)
    proc.wait()
    print(f"[gpu{gpu_index}] worker exited with code {proc.returncode}", flush=True)


threads = [threading.Thread(target=run_worker, args=(g, a)) for g, a in enumerate(assignments) if a]
for t in threads:
    t.start()
for t in threads:
    t.join()

# Merge per-clip files into the one results file to download.
merged = []
for clip in CLIPS:
    p = os.path.join(OUT_DIR, os.path.splitext(clip)[0] + ".json")
    if os.path.exists(p):
        merged.extend(json.load(open(p)))
    else:
        print(f"MISSING: {clip} (worker failed - see its log above; rerun the cell to retry)")
json.dump(merged, open(RESULTS_PATH, "w"), indent=1)
ok = sum(r["ok"] for r in merged)
print(f"\nDONE. {len(merged)} records ({ok} ok) -> {RESULTS_PATH}  (download it from the Output panel)")

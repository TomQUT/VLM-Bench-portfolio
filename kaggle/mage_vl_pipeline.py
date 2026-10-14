import json
import os
import shutil
import statistics
import subprocess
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
ONSET_S = {"Auger_to_Worker_Collision.mp4": 2.0,  # labels/clips.csv
           "Crushing_Between_Truck_and_Infrastructure.mp4": 0.0,
           "Edge_and_Rollover_Hazard__.mp4": 3.0}

WORK = Path("/kaggle/working")
WRITABLE_VIDEO_DIR = WORK / "videos"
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

# ============================================================
# 3. Ensure Mage-VL checkpoint is ready
# ============================================================
MODEL_PATH = snapshot_download("microsoft/Mage-VL")

# ============================================================
# 4. The pipeline (runs in its own process per clip)
#
#   camera -> [perception]  every new chunk: cut, codec-encode ONCE, vision tokens ONCE,
#                           gate over the last 4 chunks' cached tokens. Never waits.
#          -> [reasoning]   when the gate opens and the reasoner is idle: JSON prompt on
#                           that chunk (2nd GPU if there is one). Alert = the moment
#                           "hazard_present": true is written. Stops early on false.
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

PIPELINE_SOURCE = r'''
import json, math, os, queue, re, subprocess, sys, threading, time
import cv2
import torch
from transformers import (AutoModelForCausalLM, AutoProcessor, LogitsProcessorList,
                          StoppingCriteria, StoppingCriteriaList)

cfg = json.loads(sys.argv[1])
VIDEO, CHUNK, MP, TAU = cfg["video"], cfg["chunk_sec"], cfg["max_pixels"], cfg["gate_threshold"]
WORK_DIR, HISTORY = cfg["work_dir"], 4
os.makedirs(WORK_DIR, exist_ok=True)


def log(kind, **rec):
    print(kind + " " + json.dumps(rec), flush=True)


def load(dev):
    return AutoModelForCausalLM.from_pretrained(
        cfg["model_path"], trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(dev).eval()


t_load = time.time()
processor = AutoProcessor.from_pretrained(cfg["model_path"], trust_remote_code=True)
GATE_DEV = "cuda:0"
REASON_DEV = "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"
gate_model = load(GATE_DEV)
reason_model = load(REASON_DEV)  # own copy even on one GPU: the gate's vision pass swaps RoPE buffers in place
gate = gate_model.model._load_streammind_gate()
load_s = time.time() - t_load

prompt = processor.apply_chat_template(
    [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": cfg["prompt"]}]}],
    tokenize=False, add_generation_prompt=True)


def cut(start, end, name):
    out = os.path.join(WORK_DIR, name)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", VIDEO, "-ss", f"{start:.3f}",
                    "-t", f"{end - start:.3f}", "-an", "-c:v", "libx264", "-preset", "ultrafast",
                    "-crf", "18", out], check=True)
    return out


def encode(path):
    return processor(text=[prompt], videos=[path], video_backend="codec",
                     codec_config={"patch": 16, "max_pixels": MP}, max_pixels=MP,
                     return_tensors="pt", padding=False)


def on(inputs, dev, dtype):
    return {k: (v.to(device=dev, dtype=dtype) if k == "pixel_values" else v.to(dev)) for k, v in inputs.items()}


@torch.inference_mode()
def vision_tokens(inputs):
    x = on(inputs, GATE_DEV, gate_model.dtype)
    return gate_model.model._streammind_vision_tokens(
        x["pixel_values"], x["image_grid_thw"], patch_positions=x.get("patch_positions"))


@torch.inference_mode()
def gate_prob(history):
    bounds = torch.tensor([h.shape[1] for h in history]).cumsum(0)
    logits = gate(torch.cat(history, dim=1), response_positions=bounds.tolist())[0]
    return torch.softmax(logits[int(bounds[-1]) - 1].float(), dim=-1)[1].item()


class Clock:
    def __init__(self, prompt_len):
        self.n, self.t0 = prompt_len, time.time()
        self.ttft = self.decision = self.value = None

    def __call__(self, input_ids, scores):
        torch.cuda.synchronize(REASON_DEV)
        now = time.time() - self.t0
        if self.ttft is None:
            self.ttft = now
        elif self.decision is None:
            text = processor.tokenizer.decode(input_ids[0, self.n:], skip_special_tokens=True)
            m = re.search(r'"hazard_present"\s*:\s*(true|false)', text)
            if m:
                self.decision, self.value = now, m.group(1) == "true"
        return scores


class StopIfSafe(StoppingCriteria):
    def __init__(self, clock):
        self.clock = clock

    def __call__(self, input_ids, scores, **kwargs):
        return torch.full((input_ids.shape[0],), self.clock.value is False,
                          dtype=torch.bool, device=input_ids.device)


def reason(inputs):
    x = on(inputs, REASON_DEV, reason_model.dtype)
    n = x["input_ids"].shape[1]
    clock = Clock(n)
    with torch.inference_mode():
        out = reason_model.generate(**x, max_new_tokens=512, do_sample=False,
                                    logits_processor=LogitsProcessorList([clock]),
                                    stopping_criteria=StoppingCriteriaList([StopIfSafe(clock)]))
    text = processor.tokenizer.decode(out[0, n:], skip_special_tokens=True).strip()
    return text, int(out.shape[1] - n), clock


# warm-up before the camera starts (gate weights, CUDA kernels on both devices)
t_warm = time.time()
w = encode(cut(0, CHUNK, "warmup.mp4"))
gate_prob([vision_tokens(w)])
reason(w)
torch.cuda.synchronize(GATE_DEV); torch.cuda.synchronize(REASON_DEV)
warmup_s = time.time() - t_warm

cap = cv2.VideoCapture(VIDEO)
duration = cap.get(cv2.CAP_PROP_FRAME_COUNT) / cap.get(cv2.CAP_PROP_FPS)
cap.release()
n_chunks = math.ceil(duration / CHUNK - 1e-6)
arrival = [min(duration, (k + 1) * CHUNK) for k in range(n_chunks)]

jobs = queue.Queue()
busy = threading.Event()
T_s = time.time()  # camera starts streaming
now = lambda: time.time() - T_s


def reasoner():
    while True:
        job = jobs.get()
        if job is None:
            return
        start = now()
        try:
            text, gen_tokens, clock = reason(job["inputs"])
            log("REASON", t=job["t"], triggered_at=job["triggered_at"], started_at=round(start, 2),
                ttft_s=round(clock.ttft, 2), decision_at=round(start + clock.decision, 2) if clock.decision else None,
                hazard=clock.value, done_at=round(now(), 2), gen_tokens=gen_tokens,
                stopped_early=clock.value is False, response=text, ok=True)
        except Exception as e:
            log("REASON", t=job["t"], triggered_at=job["triggered_at"], ok=False, error=str(e)[:300])
        busy.clear()


thread = threading.Thread(target=reasoner, daemon=True)
thread.start()

history, k_next = [], 0
while k_next < n_chunks:
    ready = [k for k in range(k_next, n_chunks) if arrival[k] <= now()]
    if not ready:
        time.sleep(0.01)
        continue
    k = ready[-1]
    skipped, k_next = k - k_next, k + 1
    start, end = k * CHUNK, arrival[k]
    t_a = time.time()
    path = cut(start, end, f"chunk_{k:03d}.mp4")
    t_b = time.time()
    try:
        inputs = encode(path)
    except Exception as e:
        log("PERCEIVE", t=[round(start, 2), round(end, 2)], error=str(e)[:300])
        continue
    t_c = time.time()
    history = (history + [vision_tokens(inputs)])[-HISTORY:]
    p = gate_prob(history)
    torch.cuda.synchronize(GATE_DEV)
    t_d = time.time()
    sent = p >= TAU and not busy.is_set()
    if sent:
        busy.set()
        jobs.put({"t": [round(start, 2), round(end, 2)], "inputs": inputs, "triggered_at": round(now(), 2)})
    log("PERCEIVE", t=[round(start, 2), round(end, 2)], arrived_at=round(end, 2), processed_at=round(now(), 2),
        skipped_chunks=skipped, cut_s=round(t_b - t_a, 2), codec_s=round(t_c - t_b, 2),
        vision_gate_s=round(t_d - t_c, 2), canvases=int(inputs["image_grid_thw"][:, 0].sum()),
        gate_p=round(p, 4), gate_open=p >= TAU, sent_to_reasoner=sent, reasoner_busy=p >= TAU and not sent)

jobs.put(None)
thread.join()
log("TIMING", clip_s=round(duration, 2), load_s=round(load_s, 2), warmup_s=round(warmup_s, 2),
    stream_wall_s=round(now(), 2), gate_device=GATE_DEV, reason_device=REASON_DEV)
'''
PIPELINE_SCRIPT = WORK / "mage_vl_pipeline_worker.py"
PIPELINE_SCRIPT.write_text(PIPELINE_SOURCE)

# ============================================================
# 5. Run each clip through the pipeline, one clip at a time
# ============================================================
CONFIGS = [(2.0, 150000), (1.0, 150000)]  # (chunk_sec, max_pixels)
GATE_THRESHOLD = 0.4
EVENTS_PATH = WORK / "mage_vl_pipeline.json"
SUMMARY_PATH = WORK / "mage_vl_pipeline_summary.json"

events = json.load(open(EVENTS_PATH)) if EVENTS_PATH.exists() else []
summary = json.load(open(SUMMARY_PATH)) if SUMMARY_PATH.exists() else []
done = {(s["config"], s["video"]) for s in summary}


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


for chunk, mp in CONFIGS:
    config = f"{chunk:g}s chunks {mp // 1000}k"
    for clip_name in TARGET_CLIPS:
        if (config, clip_name) in done:
            continue
        work_dir = WORK / f".pipeline_{Path(clip_name).stem}_{chunk:g}s_{mp}"
        shutil.rmtree(work_dir, ignore_errors=True)
        print(f"\n{'='*75}\nPIPELINE: {clip_name} ({config})\n{'='*75}", flush=True)

        cfg = {"video": clip_paths[clip_name], "chunk_sec": chunk, "max_pixels": mp,
               "gate_threshold": GATE_THRESHOLD, "work_dir": str(work_dir / "chunks"),
               "model_path": MODEL_PATH, "prompt": JSON_PROMPT}
        env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
               "ONLINE_CODEC_CACHE_DIR": str(work_dir / "codec")}
        proc = subprocess.Popen(["python", "-u", str(PIPELINE_SCRIPT), json.dumps(cfg)], env=env,
                                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1)
        proc.stdin.write("y\ny\ny\n")
        proc.stdin.close()

        perceive, reasons, timing = [], [], {}
        for line in proc.stdout:
            kind, _, payload = line.partition(" ")
            if kind in ("PERCEIVE", "REASON", "TIMING"):
                rec = json.loads(payload)
                if kind == "PERCEIVE":
                    perceive.append(rec)
                    if "error" in rec:
                        print(f"  perceive {rec['t']} ERROR {rec['error']}", flush=True)
                    else:
                        print(f"  [{rec['processed_at']:6.2f}s] chunk {rec['t'][0]:4.1f}-{rec['t'][1]:4.1f}s "
                              f"gate={rec['gate_p']:.2f} cut {rec['cut_s']}s codec {rec['codec_s']}s "
                              f"vision+gate {rec['vision_gate_s']}s "
                              f"{'-> REASONER' if rec['sent_to_reasoner'] else '(reasoner busy)' if rec['reasoner_busy'] else ''}",
                              flush=True)
                elif kind == "REASON":
                    reasons.append(rec)
                    print(f"  [{rec.get('done_at', 0):6.2f}s] REASONED chunk {rec['t']} hazard={rec.get('hazard')} "
                          f"decided at {rec.get('decision_at')}s -> {rec.get('response', rec.get('error', ''))[:120]}",
                          flush=True)
                else:
                    timing = rec
            elif "warn" not in line.lower():
                print(f"  {line}", end="", flush=True)
        proc.wait()
        if proc.returncode != 0 or not perceive:
            print(f"  pipeline exited with code {proc.returncode} - nothing saved for this clip")
            continue

        onset = ONSET_S[clip_name]
        is_hazard = lambda t: (t[0] + t[1]) / 2 >= onset
        for r in reasons:
            k = int(round(r["t"][0] * 2)) + 1
            n = int(round((r["t"][1] - r["t"][0]) * 2)) + 1
            answer = parse_json_answer(r.get("response", "")) if r.get("ok") else None
            if answer is None and r.get("hazard") is not None:
                answer = {"hazard_present": r["hazard"]}  # stopped early after "hazard_present": false
            r.update(model=f"microsoft/Mage-VL pipeline ({config})", config=config, prompt="json",
                     video=clip_name, window=[f"frame-{i:04d}.png" for i in range(k, k + n)], answer=answer)
        alerted = {tuple(r["t"]): r for r in reasons if r.get("hazard")}
        hits = [r for r in alerted.values() if is_hazard(r["t"])]
        first = min(hits, key=lambda r: r["decision_at"]) if hits else None
        seen = [p for p in perceive if "error" not in p]
        latencies = [r["decision_at"] - r["t"][1] for r in reasons if r.get("decision_at") is not None]
        s = {
            "config": config, "video": clip_name, "onset_s": onset,
            "first_alert_s": first["decision_at"] if first else None,
            "detection_delay_s": round(first["decision_at"] - onset, 2) if first else None,
            "chunks": len(seen),
            "chunks_correct": sum((tuple(p["t"]) in alerted) == is_hazard(p["t"]) for p in seen),
            "false_alerts": sum(not is_hazard(r["t"]) for r in alerted.values()),
            "chunks_reasoned": len(reasons),
            "chunks_gate_closed": sum(not p["gate_open"] for p in seen),
            "chunks_reasoner_busy": sum(p["reasoner_busy"] for p in seen),
            "chunks_skipped_by_perception": sum(p["skipped_chunks"] for p in seen),
            "perception_lag_s_max": round(max(p["processed_at"] - p["arrived_at"] for p in seen), 2),
            "alert_latency_after_chunk_s_median": round(statistics.median(latencies), 2) if latencies else None,
            **timing,
        }
        print(f"  RESULT: hazard starts {onset}s, first correct alert {s['first_alert_s']}s "
              f"-> detection {s['detection_delay_s']}s | {s['chunks_correct']}/{s['chunks']} chunks correct, "
              f"{s['false_alerts']} false alerts | reasoned {s['chunks_reasoned']}, busy {s['chunks_reasoner_busy']}, "
              f"gate closed {s['chunks_gate_closed']} | perception lag max {s['perception_lag_s_max']}s, "
              f"alert latency after chunk (median) {s['alert_latency_after_chunk_s_median']}s", flush=True)

        events.extend([{"prompt": "perceive", "config": config, "video": clip_name, **p} for p in perceive] + reasons)
        summary.append(s)
        json.dump(events, open(EVENTS_PATH, "w"), indent=1)
        json.dump(summary, open(SUMMARY_PATH, "w"), indent=1)

print(f"\nPipeline completed. {len(summary)} clip runs -> {SUMMARY_PATH}")

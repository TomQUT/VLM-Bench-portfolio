import json
import os
import queue
import shutil
import subprocess
import threading
import time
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
     'FORCE_GENERATE = os.environ.get("MAGE_FORCE_GENERATE") == "1"\n'
     'import re\nimport time\n'
     'CUT_TIMES = {}'),
    ('        extract_subclip(video_path, start, duration, clip_path)\n',
     '        _t = time.time()\n'
     '        extract_subclip(video_path, start, duration, clip_path)\n'
     '        CUT_TIMES[round(start, 3)] = time.time() - _t\n'),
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
     '            "-an", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",\n'),
    ('''@torch.inference_mode()
def generate_current_segment(model, processor, inputs: dict, max_new_tokens: int) -> str:
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
    )
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()''',
     '''# Runs once per decoding step: time to first token, and time until
# "hazard_present": true/false has been emitted (when an alert could fire).
class _Clock:
    def __init__(self, tokenizer, prompt_len):
        self.tok, self.n, self.t0 = tokenizer, prompt_len, time.time()
        self.ttft = self.decision = None

    def __call__(self, input_ids, scores):
        torch.cuda.synchronize()
        now = time.time() - self.t0
        if self.ttft is None:
            self.ttft = now
        elif self.decision is None:
            text = self.tok.decode(input_ids[0, self.n:], skip_special_tokens=True)
            if re.search(r'"hazard_present"\\s*:\\s*(true|false)', text):
                self.decision = now
        return scores


@torch.inference_mode()
def generate_current_segment(model, processor, inputs: dict, max_new_tokens: int):
    from transformers import LogitsProcessorList
    clock = _Clock(processor.tokenizer, inputs["input_ids"].shape[1])
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        logits_processor=LogitsProcessorList([clock]),
    )
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    text = processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return text, int(new_tokens.shape[0]), clock.ttft, clock.decision'''),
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
                text, rec["gen_tokens"], rec["ttft_s"], rec["decision_s"] = generate_current_segment(
                    model, processor, inputs, args.max_new_tokens)
                rec["ok"] = True
            except Exception as error:
                text, rec["ok"] = f"(generate failed: {error})", False
            torch.cuda.synchronize()
            rec.update(response=text, wall_s=round(time.time() - t0, 2),
                       peak_mem_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2))
            print(f"[t={start:.1f}-{end:.1f}s] gate=response (p={probability:.2f}) {rec['wall_s']}s -> {text}")
        cut_s = CUT_TIMES.get(round(start, 3), 0.0)
        rec.update(cut_s=round(cut_s, 2), encode_s=round(prep_s - cut_s, 2), prep_s=round(prep_s, 2),
                   gate_s_clip=round(gate_s, 2))
        print("RESULT " + json.dumps(rec), flush=True)'''),
    # timing: load, per-segment cut+codec encode, gate, generate, whole clip
    ('    args = parse_args()\n',
     '    args = parse_args()\n    import json, time\n    T0 = time.time()\n'),
    ('    ).to(args.device).eval()\n',
     '    ).to(args.device).eval()\n    load_s = time.time() - T0\n    T1 = time.time()\n'),
    ('    segments = []\n    timestamps = []\n',
     '    segments = []\n    timestamps = []\n    prep_times = []\n'),
    ('        end = min(duration, start + args.segment_sec)\n',
     '        end = min(duration, start + args.segment_sec)\n        t_prep = time.time()\n'),
    ('            timestamps.append((start, end))\n',
     '            timestamps.append((start, end))\n            torch.cuda.synchronize()\n'
     '            prep_times.append(time.time() - t_prep)\n'),
    ('    visual_segments = [gate_inputs(segment) for segment in segments]\n',
     '    torch.cuda.synchronize(); t_gate = time.time()\n'
     '    visual_segments = [gate_inputs(segment) for segment in segments]\n'),
    ('    probabilities = torch.softmax(logits[boundaries].float(), dim=-1)[:, 1].tolist()\n',
     '    probabilities = torch.softmax(logits[boundaries].float(), dim=-1)[:, 1].tolist()\n'
     '    gate_s = time.time() - t_gate\n'),
    ('    for (start, end), inputs, probability in zip(\n'
     '        timestamps, segments, probabilities, strict=True,\n'
     '    ):\n',
     '    for (start, end), inputs, probability, prep_s in zip(\n'
     '        timestamps, segments, probabilities, prep_times, strict=True,\n'
     '    ):\n'),
    ('\n\nif __name__ == "__main__":',
     '\n    total_s = time.time() - T1\n'
     '    print("TIMING " + json.dumps({"clip_s": round(duration, 2), "load_s": round(load_s, 2),\n'
     '          "cut_s": round(sum(CUT_TIMES.values()), 2),\n'
     '          "encode_s": round(sum(prep_times) - sum(CUT_TIMES.values()), 2),\n'
     '          "prep_s": round(sum(prep_times), 2), "gate_s": round(gate_s, 2),\n'
     '          "pipeline_s": round(total_s, 2), "realtime_factor": round(total_s / duration, 2)}), flush=True)\n'
     '\n\nif __name__ == "__main__":'),
]
for old, new in patches:
    assert old in src, f"Upstream script changed, patch not found:\n{old[:80]}"
    src = src.replace(old, new)
PATCHED_SCRIPT = MAGE_REPO / "mage_vl" / "inference_streaming_json.py"
PATCHED_SCRIPT.write_text(src)

# Live variant: the clip plays back in real time like a camera feed. Whenever the model is
# free it takes the newest rolling window (last --segment_sec seconds, ending "now"),
# encodes it, scores the gate, and if the gate opens, reasons on it. No fixed chunk grid.
LIVE_MAIN = '''    reader = VideoReader(args.video, ctx=cpu(0), num_threads=1)
    duration = len(reader) / float(reader.get_avg_fps())
    del reader
    clip_dir = Path(os.environ["STREAMMIND_CLIP_CACHE"])
    clip_dir.mkdir(parents=True, exist_ok=True)
    window = args.segment_sec

    # Warm-up before the camera starts: the gate loads its weights on first call
    # (13-15 s in the first live run), and the first generate pays CUDA warm-up.
    t_warm = time.time()
    warm = to_device(build_segment_inputs(processor, args.video, 0.5, 0.5 + window, args.video_backend,
                                          clip_dir, args.num_frames, args.cur_fps), args.device, model.dtype)
    with torch.inference_mode():
        model.streammind_gate_forward_segments([gate_inputs(warm)])
        model.generate(**warm, max_new_tokens=1, do_sample=False)
    torch.cuda.synchronize()
    warmup_s = time.time() - t_warm
    del warm
    torch.cuda.empty_cache()

    T_s = time.time()  # camera starts streaming
    while True:
        now = time.time() - T_s
        if now < window:
            time.sleep(0.05)
            continue
        end = round(min(now, duration), 2)
        start = round(end - window, 2)
        rec = {"t": [start, end], "picked_s": round(now, 2)}

        t_prep = time.time()
        inputs = build_segment_inputs(processor, args.video, start, end, args.video_backend,
                                      clip_dir, args.num_frames, args.cur_fps)
        if inputs is None:
            continue
        inputs = to_device(inputs, args.device, model.dtype)
        torch.cuda.synchronize()
        cut_s = CUT_TIMES.get(round(start, 3), 0.0)
        rec.update(cut_s=round(cut_s, 2), encode_s=round(time.time() - t_prep - cut_s, 2),
                   canvases=int(inputs["image_grid_thw"][:, 0].sum()),
                   prompt_tokens=int(inputs["input_ids"].shape[1]))

        t_gate = time.time()
        with torch.inference_mode():
            logits = model.streammind_gate_forward_segments([gate_inputs(inputs)])[0]
        p = torch.softmax(logits[-1].float(), dim=-1)[1].item()
        rec.update(gate_s=round(time.time() - t_gate, 2), gate_p=round(p, 4),
                   gate_fired=p >= args.gate_threshold)

        if rec["gate_fired"] or FORCE_GENERATE:
            gen_start = time.time() - T_s
            try:
                text, rec["gen_tokens"], ttft, decision = generate_current_segment(
                    model, processor, inputs, args.max_new_tokens)
                rec["ok"] = True
            except Exception as error:
                text, rec["ok"], ttft, decision = f"(generate failed: {error})", False, None, None
            torch.cuda.empty_cache()
            done = time.time() - T_s
            rec.update(response=text, wall_s=round(done - gen_start, 2), ttft_s=ttft,
                       decision_at_s=round(gen_start + decision, 2) if decision is not None else None)
        rec["done_s"] = round(time.time() - T_s, 2)
        print(f"[stream {rec['done_s']:6.2f}s] window {start:.2f}-{end:.2f}s gate={p:.2f} "
              f"-> {rec.get('response', 'silent')[:150]}", flush=True)
        print("RESULT " + json.dumps(rec), flush=True)
        if end >= duration:
            break
    print("TIMING " + json.dumps({"clip_s": round(duration, 2), "load_s": round(load_s, 2),
                                  "warmup_s": round(warmup_s, 2),
                                  "stream_wall_s": round(time.time() - T_s, 2)}), flush=True)


if __name__ == "__main__":
    main()
'''
LIVE_SCRIPT = MAGE_REPO / "mage_vl" / "inference_streaming_live.py"
LIVE_SCRIPT.write_text(src[:src.index("    reader = VideoReader(")] + LIVE_MAIN)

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


RUN_SWEEP = True  # False = skip straight to the live run (section 6)
# (segment_sec, max_pixels). Cheapest first; 4s @ 300k may OOM on a T4 (fine on the Orin).
CONFIGS = [(2, 150000), (2, 300000), (4, 150000), (4, 300000)]
RESULTS_PATH = "/kaggle/working/mage_vl_sweep.json"
TIMING_PATH = "/kaggle/working/mage_vl_sweep_timing.json"

results = json.load(open(RESULTS_PATH)) if os.path.exists(RESULTS_PATH) else []
timings = json.load(open(TIMING_PATH)) if os.path.exists(TIMING_PATH) else []
lock = threading.Lock()


def model_name(seg, mp):
    return f"microsoft/Mage-VL (codec {seg}s {mp // 1000}k)"


def stream_clip(clip_name, path, gpu, seg, mp):
    tag = f"gpu{gpu} {seg}s/{mp // 1000}k {clip_name[:20]}"
    cache = WRITABLE_VIDEO_DIR / f".cache_{Path(clip_name).stem}_{seg}s_{mp}"
    shutil.rmtree(cache, ignore_errors=True)  # no cached cuts/codec output -> honest timings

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
    t_start = time.time()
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
    timing = None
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
        elif line.startswith("TIMING "):
            timing = {"model": model_name(seg, mp), "video": clip_name, "gpu": gpu,
                      **json.loads(line[len("TIMING "):])}
        elif "warn" not in line.lower():
            print(f"[{tag}] {line}", end="", flush=True)
    proc.wait()
    if timing and clip_results:
        # alert latency after a segment ends = its encode + its share of the gate + time to "hazard_present"
        for r in clip_results:
            r["alert_latency_s"] = round(r["encode_s"] + r["gate_s_clip"] / len(clip_results)
                                         + (r.get("decision_s") or r.get("wall_s", 0)), 2)
        timing["process_wall_s"] = round(time.time() - t_start, 2)
        timing["generate_s"] = round(sum(r.get("wall_s", 0) for r in clip_results), 2)
        timing["worst_alert_latency_s"] = max(r["alert_latency_s"] for r in clip_results)
        timing["worst_full_json_latency_s"] = round(max(
            r["encode_s"] + r["gate_s_clip"] / len(clip_results) + r.get("wall_s", 0) for r in clip_results), 2)
        print(f"[{tag}] TIMING {clip_name}: {timing['clip_s']}s clip -> pipeline {timing['pipeline_s']}s "
              f"(ffmpeg cut {timing['cut_s']}s, codec encode {timing['encode_s']}s, gate {timing['gate_s']}s, "
              f"generate {timing['generate_s']}s), realtime x{timing['realtime_factor']}, "
              f"worst alert latency {timing['worst_alert_latency_s']}s after segment end "
              f"(full JSON {timing['worst_full_json_latency_s']}s), model load {timing['load_s']}s", flush=True)
    if proc.returncode != 0:
        print(f"[{tag}] process exited with code {proc.returncode} (likely OOM) - no results saved for this clip")
        return
    with lock:
        results.extend(clip_results)
        json.dump(results, open(RESULTS_PATH, "w"), indent=1)
        if timing:
            timings.append(timing)
            json.dump(timings, open(TIMING_PATH, "w"), indent=1)


done = {(r["model"], r["video"]) for r in results}
jobs = queue.Queue()
for seg, mp in CONFIGS:
    for clip_name in TARGET_CLIPS:
        if RUN_SWEEP and (model_name(seg, mp), clip_name) not in done:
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

# ============================================================
# 6. Live: each clip plays back in real time, rolling window, gate decides
# ============================================================
LIVE_CONFIGS = [(2, 150000), (4, 150000)]  # (window_sec, max_pixels)
ONSET_S = {"Auger_to_Worker_Collision.mp4": 2.0,  # labels/clips.csv
           "Crushing_Between_Truck_and_Infrastructure.mp4": 0.0,
           "Edge_and_Rollover_Hazard__.mp4": 3.0}
LIVE_PATH = "/kaggle/working/mage_vl_live_v2.json"
LIVE_SUMMARY_PATH = "/kaggle/working/mage_vl_live_summary_v2.json"

live = json.load(open(LIVE_PATH)) if os.path.exists(LIVE_PATH) else []
live_summary = json.load(open(LIVE_SUMMARY_PATH)) if os.path.exists(LIVE_SUMMARY_PATH) else []


def live_name(seg, mp):
    return f"microsoft/Mage-VL live (codec {seg}s {mp // 1000}k)"


def live_clip(clip_name, path, gpu, seg, mp):
    name = live_name(seg, mp)
    tag = f"gpu{gpu} LIVE {seg}s/{mp // 1000}k {clip_name[:20]}"
    cache = WRITABLE_VIDEO_DIR / f".live_{Path(clip_name).stem}_{seg}s_{mp}"
    shutil.rmtree(cache, ignore_errors=True)

    print(f"\n{'='*75}\nLIVE STREAM: {clip_name} on GPU {gpu} ({seg}s window, {mp} px)\n{'='*75}", flush=True)
    cmd = [
        "python", "-u", str(LIVE_SCRIPT),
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
           "MAGE_FORCE_GENERATE": "0"}
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
    )
    proc.stdin.write("y\ny\ny\n")
    proc.stdin.close()

    recs, timing = [], {}
    for line in proc.stdout:
        if line.startswith("RESULT "):
            rec = json.loads(line[len("RESULT "):])
            k = int(round(rec["t"][0] * 2)) + 1
            n = int(round((rec["t"][1] - rec["t"][0]) * 2)) + 1
            recs.append({
                "model": name, "prompt": "json", "video": clip_name,
                "window": [f"frame-{i:04d}.png" for i in range(k, k + n)],
                "segment_sec": seg, "max_pixels": mp,
                "answer": parse_json_answer(rec["response"]) if rec.get("ok") else None,
                **rec,
            })
        elif line.startswith("TIMING "):
            timing = json.loads(line[len("TIMING "):])
        elif "warn" not in line.lower():
            print(f"[{tag}] {line}", end="", flush=True)
    proc.wait()
    if proc.returncode != 0 or not recs:
        print(f"[{tag}] process exited with code {proc.returncode} - nothing saved for this clip")
        return

    onset = ONSET_S[clip_name]
    is_hazard = lambda r: (r["t"][0] + r["t"][1]) / 2 >= onset
    says_hazard = lambda r: bool((r.get("answer") or {}).get("hazard_present"))
    alert_time = lambda r: r.get("decision_at_s") or r["done_s"]
    hits = [r for r in recs if says_hazard(r) and is_hazard(r)]
    first = min(hits, key=alert_time) if hits else None
    s = {
        "model": name, "video": clip_name, "gpu": gpu, "onset_s": onset,
        "windows_processed": len(recs),
        "windows_correct": sum(says_hazard(r) == is_hazard(r) for r in recs),
        "false_alerts": sum(says_hazard(r) and not is_hazard(r) for r in recs),
        "first_alert_s": alert_time(first) if first else None,
        "detection_delay_s": round(alert_time(first) - onset, 2) if first else None,
        **timing,
    }
    print(f"[{tag}] RESULT {clip_name}: hazard starts {onset}s, first correct alert at "
          f"{s['first_alert_s']}s -> detected {s['detection_delay_s']}s after onset | "
          f"{s['windows_correct']}/{s['windows_processed']} windows correct, {s['false_alerts']} false alerts",
          flush=True)
    with lock:
        live.extend(recs)
        live_summary.append(s)
        json.dump(live, open(LIVE_PATH, "w"), indent=1)
        json.dump(live_summary, open(LIVE_SUMMARY_PATH, "w"), indent=1)


live_done = {(s["model"], s["video"]) for s in live_summary}
live_jobs = queue.Queue()
for seg, mp in LIVE_CONFIGS:
    for clip_name in TARGET_CLIPS:
        if (live_name(seg, mp), clip_name) not in live_done:
            live_jobs.put((clip_name, seg, mp))
print(f"\n{live_jobs.qsize()} live clip runs to do ({len(live_done)} already saved)")


def run_live_gpu(gpu):
    while True:
        try:
            clip_name, seg, mp = live_jobs.get_nowait()
        except queue.Empty:
            return
        live_clip(clip_name, clip_paths[clip_name], gpu, seg, mp)


LIVE_PARALLEL = 1  # 1 = one live clip at a time, so CPU-side cut/encode timings aren't shared
threads = [threading.Thread(target=run_live_gpu, args=(g,)) for g in range(LIVE_PARALLEL)]
for t in threads:
    t.start()
for t in threads:
    t.join()

print(f"\nLive completed. {len(live_summary)} clip runs -> {LIVE_SUMMARY_PATH}")

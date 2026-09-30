#!/usr/bin/env python3
"""VLM hazard-reasoning bench: 4 local ollama VLMs x 5 mining frames x 2 prompts."""
import base64, json, os, time, urllib.request, traceback

FRAMES_DIR = "/home/user/EGH490-1/Testing Frames"
OUT_DIR    = os.path.dirname(os.path.abspath(__file__))
URL        = "http://localhost:11434/api/generate"

FRAMES = ["frame-004.png","frame-005.png","frame-006.png","frame-007.png","frame-008.png"]

# qwen3-vl ignores think=False, so it needs headroom for its reasoning trace.
MODELS = [
    ("minicpm-v4.6:latest", 512),
    ("gemma4:e2b",          512),
    ("qwen3.5:4b",          512),
    ("qwen3-vl:4b",         1100),
]

P_OPEN = (
    "You are a safety monitoring system for an open-pit mine site. "
    "Look at this image and answer:\n"
    "1. Is there a safety hazard present? Yes or no.\n"
    "2. If yes, what specific hazard, and who is at risk?\n"
    "3. How urgent is it?\n"
    "Be concise and specific about what you actually see."
)

P_JSON = (
    "You are a safety monitoring system for an open-pit mine site. Analyse the image and reply "
    "with ONLY a JSON object, no other text, matching exactly this schema:\n"
    '{"hazard_present": true|false, '
    '"hazard_type": "<one of: struck_by, caught_in_between, proximity_to_plant, '
    'fall_from_height, ppe_violation, vehicle_collision, none>", '
    '"persons_at_risk": <integer>, '
    '"equipment_involved": "<short description>", '
    '"severity": "<low|medium|high|critical>", '
    '"rationale": "<one sentence citing visual evidence>"}'
)
PROMPTS = [("open", P_OPEN), ("json", P_JSON)]

def b64(p):
    with open(p, "rb") as f:
        return base64.b64encode(f.read()).decode()

def call(model, prompt, img, num_predict, timeout=2400):
    payload = {
        "model": model, "prompt": prompt, "images": [img],
        "stream": False, "think": False, "keep_alive": "10m",
        "options": {"temperature": 0, "seed": 42, "num_predict": num_predict},
    }
    req = urllib.request.Request(URL, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    r["_wall_s"] = time.time() - t0
    return r

results = []
imgs = {f: b64(os.path.join(FRAMES_DIR, f)) for f in FRAMES}
total = len(MODELS) * len(FRAMES) * len(PROMPTS)
n = 0
t_start = time.time()

for model, npred in MODELS:
    print(f"\n{'='*70}\n### {model}\n{'='*70}", flush=True)
    # warm the model so load time isn't charged to the first frame
    try:
        call(model, "hi", imgs[FRAMES[0]], 8, timeout=1800)
    except Exception as e:
        print(f"  warmup failed: {e}", flush=True)
    for pname, ptext in PROMPTS:
        for fr in FRAMES:
            n += 1
            rec = {"model": model, "prompt": pname, "frame": fr}
            try:
                r = call(model, ptext, imgs[fr], npred)
                ec = r.get("eval_count") or 0
                ed = (r.get("eval_duration") or 0) / 1e9
                rec.update({
                    "ok": True,
                    "response": r.get("response") or "",
                    "thinking": r.get("thinking") or "",
                    "done_reason": r.get("done_reason"),
                    "wall_s": round(r["_wall_s"], 2),
                    "total_s": round((r.get("total_duration") or 0)/1e9, 2),
                    "load_s": round((r.get("load_duration") or 0)/1e9, 2),
                    "prompt_tokens": r.get("prompt_eval_count"),
                    "prompt_eval_s": round((r.get("prompt_eval_duration") or 0)/1e9, 2),
                    "gen_tokens": ec,
                    "gen_s": round(ed, 2),
                    "tok_per_s": round(ec/ed, 2) if ed > 0 else None,
                })
                print(f"[{n:2d}/{total}] {model:20s} {pname:4s} {fr}  "
                      f"{rec['wall_s']:7.1f}s  {ec:4d}tok @ {rec['tok_per_s']}t/s  "
                      f"({rec['done_reason']})", flush=True)
            except Exception as e:
                rec.update({"ok": False, "error": f"{type(e).__name__}: {e}",
                            "trace": traceback.format_exc()[-1500:]})
                print(f"[{n:2d}/{total}] {model:20s} {pname:4s} {fr}  ERROR {e}", flush=True)
            results.append(rec)
            with open(os.path.join(OUT_DIR, "results.json"), "w") as f:
                json.dump(results, f, indent=2)

print(f"\nDONE in {(time.time()-t_start)/60:.1f} min -> results.json", flush=True)

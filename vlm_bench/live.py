"""Live mode: each clip plays back in real time as a camera feed at the benchmark
fps, and whenever the model is free it gets the newest window_size frames.
The alert time is when "hazard_present" streams out of the model, so the
result is how long after a hazard starts it is raised, not per-call speed.
"""
import json
import os
import re
import statistics
import time
import urllib.request

from vlm_bench.answers import parse_json_answer
from vlm_bench.frames import extract_frames
from vlm_bench.ollama_backend import _encode_image_base64
from vlm_bench.prompts import json_prompt
from vlm_bench.runner import make_warm_up_frames, warm_up
from vlm_bench.scoring import is_hazard_window, load_labels

DECISION_RE = re.compile(r'"hazard_present"\s*:\s*(true|false)')


def stream_call(backend, frame_paths, clock):
    """One streamed ollama call. Stops as soon as the model says hazard_present: false."""
    payload = {
        "model": backend.name,
        "prompt": json_prompt(len(frame_paths)),
        "images": [_encode_image_base64(path) for path in frame_paths],
        "stream": True,
        "think": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "seed": 42, "num_predict": backend.max_tokens, "num_ctx": backend.num_ctx},
    }
    request = urllib.request.Request(
        f"{backend.server_url}/api/generate", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    started_at = clock()
    first_token_at = decision_at = hazard = None
    text, final = "", {}
    response = urllib.request.urlopen(request, timeout=600)
    try:
        for line in response:
            chunk = json.loads(line)
            if chunk.get("response"):
                if first_token_at is None:
                    first_token_at = clock()
                text += chunk["response"]
                if decision_at is None:
                    match = DECISION_RE.search(text)
                    if match:
                        decision_at, hazard = clock(), match.group(1) == "true"
                        if not hazard:
                            break  # closing the stream makes ollama stop generating
            if chunk.get("done"):
                final = chunk
                break
    finally:
        response.close()
    return {
        "response": text, "started_at": round(started_at, 2),
        "first_token_at": round(first_token_at, 2) if first_token_at is not None else None,
        "decision_at": round(decision_at, 2) if decision_at is not None else None,
        "done_at": round(clock(), 2), "hazard": hazard, "stopped_early": hazard is False,
        "prompt_tokens": final.get("prompt_eval_count"),
        "prompt_eval_s": round(final["prompt_eval_duration"] / 1e9, 2) if final.get("prompt_eval_duration") else None,
        "gen_tokens": final.get("eval_count"),
    }


def run_clip(backend, video_path, frames, fps, window_size):
    """Plays one clip in real time; returns one record per window the model saw."""
    video_name = os.path.basename(video_path)
    arrival_s = lambda frame_number: (frame_number - 1) / fps  # frame 1 arrives at t=0
    records = []
    start = time.time()
    clock = lambda: time.time() - start
    last_end = 0

    while last_end < len(frames):
        newest = min(len(frames), int(clock() * fps) + 1)
        if newest < window_size or newest == last_end:
            time.sleep(0.01)
            continue
        window = frames[newest - window_size:newest]
        window_names = [os.path.basename(path) for path in window]
        record = {"model": f"{backend.name} live", "prompt": "json", "video": video_name,
                  "window": window_names, "window_arrived_at": round(arrival_s(newest), 2),
                  "picked_at": round(clock(), 2), "frames_never_seen": max(0, newest - window_size - last_end)}
        try:
            result = stream_call(backend, window, clock)
            answer = parse_json_answer(result["response"])
            if answer is None and result["hazard"] is not None:
                answer = {"hazard_present": result["hazard"]}  # stopped early on false
            record.update(result, ok=True, answer=answer)
        except Exception as error:
            record.update(ok=False, error=f"{type(error).__name__}: {error}")
        records.append(record)
        last_end = newest
        print(f"  [{clock():6.2f}s] {window_names[0]}..{window_names[-1]} (arrived {record['window_arrived_at']}s) "
              f"hazard={record.get('hazard')} decided at {record.get('decision_at')}s", flush=True)
    return records, round(clock(), 2)


def summarize_clip(backend_name, video_name, records, stream_wall_s, labels, fps):
    clip_label = labels.get(video_name) or {}
    truth = lambda r: is_hazard_window(video_name, r["window"], labels, fps)
    says_hazard = lambda r: bool((r.get("answer") or {}).get("hazard_present"))
    hits = [r for r in records if says_hazard(r) and truth(r) and r.get("decision_at") is not None]
    first = min(hits, key=lambda r: r["decision_at"]) if hits else None
    onset = clip_label.get("onset_s")
    latencies = [r["decision_at"] - r["window_arrived_at"] for r in records if r.get("decision_at") is not None]
    return {
        "model": backend_name, "video": video_name, "onset_s": onset,
        "first_alert_s": first["decision_at"] if first else None,
        "detection_delay_s": round(first["decision_at"] - onset, 2) if first and onset is not None else None,
        "windows_processed": len(records),
        "windows_correct": sum(says_hazard(r) == truth(r) for r in records),
        "false_alerts": sum(says_hazard(r) and not truth(r) for r in records),
        "frames_never_seen": sum(r["frames_never_seen"] for r in records),
        "alert_latency_after_window_s_median": round(statistics.median(latencies), 2) if latencies else None,
        "stream_wall_s": stream_wall_s,
    }


def run_live(backends, video_paths, fps, window_size, frames_dir, out_path, labels_path,
             force_extract=False, frame_height=None):
    labels = load_labels(labels_path)
    clips = [(path, extract_frames(path, frames_dir, fps, force=force_extract, frame_height=frame_height))
             for path in video_paths]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    summary_path = out_path.replace(".json", "-summary.json")
    all_records, summaries = [], []

    for backend in backends:
        print(f"\n{'=' * 70}\n### {backend.name} (live)\n{'=' * 70}", flush=True)
        warm_up(backend, make_warm_up_frames(os.path.dirname(out_path), window_size, frame_height))
        for video_path, frames in clips:
            video_name = os.path.basename(video_path)
            print(f"\n-- {video_name}: {len(frames)} frames at {fps} fps, playing in real time", flush=True)
            records, stream_wall_s = run_clip(backend, video_path, frames, fps, window_size)
            summary = summarize_clip(f"{backend.name} live", video_name, records, stream_wall_s, labels, fps)
            print(f"  RESULT: hazard starts {summary['onset_s']}s, first correct alert {summary['first_alert_s']}s "
                  f"-> detected {summary['detection_delay_s']}s after onset | "
                  f"{summary['windows_correct']}/{summary['windows_processed']} windows correct, "
                  f"{summary['false_alerts']} false alerts, {summary['frames_never_seen']} frames never seen | "
                  f"median alert {summary['alert_latency_after_window_s_median']}s after the window's last frame",
                  flush=True)
            all_records.extend(records)
            summaries.append(summary)
            with open(out_path, "w") as f:
                json.dump(all_records, f, indent=2)
            with open(summary_path, "w") as f:
                json.dump(summaries, f, indent=2)

    print(f"\nDONE -> {out_path} and {summary_path}", flush=True)
    return summaries

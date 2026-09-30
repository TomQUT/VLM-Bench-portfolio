"""
<summary>
The benchmark loop: given backends that implement warm_up(frame_paths) and
call(prompt_text, frame_paths) -&gt; dict, runs each over every frame window
and both hazard-reasoning prompts, writing results incrementally.
</summary>
<remarks>
A backend is duck-typed rather than an abstract base class — see
OllamaBackend (ollama_backend.py) and CosmosEdgeBackend (cosmos_backend.py).
Each backend owns its own generation budget (max_tokens).
</remarks>
"""
import json
import os
import time
import traceback

from vlm_bench.frames import build_all_windows
from vlm_bench.prompts import PROMPT_BUILDERS
from vlm_bench.report import summarize


def run_benchmark(backends, video_paths, fps, window_size, stride, frames_dir,
                   out_path, force_extract=False):
    """
    <summary>Runs every backend over every window of every video, for both
    prompts, writing one combined results file. A single-item list is
    fine — the Cosmos Edge benchmark uses this.</summary>
    <param name="backends">List of backend objects to run.</param>
    <param name="video_paths">List of video file paths.</param>
    <param name="fps">Frame extraction rate.</param>
    <param name="window_size">Frames per window.</param>
    <param name="stride">Frames between window starts.</param>
    <param name="frames_dir">Root directory for cached frame output.</param>
    <param name="out_path">Results JSON file path, written incrementally.</param>
    <param name="force_extract">Re-extract frames even if cached.</param>
    <returns>List of result records.</returns>
    """
    all_windows = build_all_windows(video_paths, frames_dir, fps, window_size, stride, force_extract)
    if not all_windows:
        raise RuntimeError("No frames extracted from any video.")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    results = []
    total_calls = len(backends) * len(all_windows) * len(PROMPT_BUILDERS)
    call_number = 0
    start_time = time.time()

    for backend in backends:
        print(f"\n{'='*70}\n### {backend.name}\n{'='*70}", flush=True)
        try:
            first_video, first_window = all_windows[0]
            backend.warm_up(first_window)
        except Exception as error:
            print(f"  warm-up failed: {error}", flush=True)

        for prompt_name, build_prompt in PROMPT_BUILDERS:
            for video_path, window_frames in all_windows:
                call_number += 1
                frame_names = []
                for frame_path in window_frames:
                    frame_names.append(os.path.basename(frame_path))
                video_name = os.path.basename(video_path)
                record = {
                    "model": backend.name,
                    "prompt": prompt_name,
                    "video": video_name,
                    "window": frame_names,
                }
                try:
                    prompt_text = build_prompt(len(window_frames))
                    call_result = backend.call(prompt_text, window_frames)
                    record.update(call_result)
                    record["ok"] = True
                    extra_note = record.pop("extra_note", "")
                    print(f"[{call_number:2d}/{total_calls}] {backend.name:24s} {prompt_name:4s} "
                          f"{video_name:24s} {frame_names}  {record['wall_s']:7.1f}s  "
                          f"{record.get('gen_tokens', 0):4d}tok @ {record.get('tok_per_s')}t/s  "
                          f"{extra_note}", flush=True)
                except Exception as error:
                    record["ok"] = False
                    record["error"] = f"{type(error).__name__}: {error}"
                    record["trace"] = traceback.format_exc()[-1500:]
                    print(f"[{call_number:2d}/{total_calls}] {backend.name:24s} {prompt_name:4s} "
                          f"{video_name:24s} {frame_names}  ERROR {error}", flush=True)

                results.append(record)
                with open(out_path, "w") as results_file:
                    json.dump(results, results_file, indent=2)

    elapsed_minutes = (time.time() - start_time) / 60
    print(f"\nDONE in {elapsed_minutes:.1f} min -> {out_path}", flush=True)
    summarize(results)
    return results

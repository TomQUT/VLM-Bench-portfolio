"""Benchmark loop: runs any backend over every window and prompt."""
import json
import os
import time
import traceback

from vlm_bench.answers import parse_json_answer
from vlm_bench.environment import run_shell
from vlm_bench.frames import build_all_windows
from vlm_bench.prompts import PROMPT_BUILDERS
from vlm_bench.report import summarize


def run_benchmark(backends, video_paths, fps, window_size, stride, frames_dir,
                  out_path, force_extract=False, frame_height=None):
    windows = build_all_windows(video_paths, frames_dir, fps, window_size, stride, force_extract,
                                frame_height)
    if not windows:
        raise RuntimeError("No frames extracted from any video.")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    total_calls = len(backends) * len(windows) * len(PROMPT_BUILDERS)
    results = []
    started = time.time()

    for backend in backends:
        print(f"\n{'=' * 70}\n### {backend.name}\n{'=' * 70}", flush=True)
        warm_up(backend, make_warm_up_frames(os.path.dirname(out_path), window_size, frame_height))
        for prompt_name, build_prompt in PROMPT_BUILDERS:
            for video_path, frames in windows:
                record = run_call(backend, prompt_name, build_prompt, video_path, frames,
                                  call_number=len(results) + 1, total_calls=total_calls)
                record["frame_height"] = frame_height
                results.append(record)
                write_results(out_path, results)

    print(f"\nDONE in {(time.time() - started) / 60:.1f} min -> {out_path}", flush=True)
    summarize(results)
    return results


def make_warm_up_frames(out_dir, count, frame_height=None):
    height = frame_height or 720
    width = round(height * 16 / 9 / 2) * 2
    path = os.path.join(out_dir, f"warm-up-blank-{height}p.png")
    if not os.path.exists(path):
        run_shell(f'ffmpeg -y -loglevel error -f lavfi -i color=black:s={width}x{height} -frames:v 1 "{path}"')
    return [path] * count


def warm_up(backend, frames):
    try:
        backend.warm_up(frames)
    except Exception as error:
        print(f"  warm-up failed: {error}", flush=True)


def run_call(backend, prompt_name, build_prompt, video_path, frames, call_number, total_calls):
    video_name = os.path.basename(video_path)
    frame_names = [os.path.basename(frame) for frame in frames]
    record = {"model": backend.name, "prompt": prompt_name, "video": video_name, "window": frame_names}
    label = (f"[{call_number:2d}/{total_calls}] {backend.name:24s} {prompt_name:4s} "
             f"{video_name:24s} {frame_names}")

    try:
        result = backend.call(build_prompt(len(frames)), frames)
        extra_note = result.pop("extra_note", "")
        record.update(result, ok=True, answer=parse_json_answer(result["response"]))
        print(f"{label}  {result['wall_s']:7.1f}s  {result.get('gen_tokens', 0):4d}tok "
              f"@ {result.get('tok_per_s')}t/s  {extra_note}", flush=True)
    except Exception as error:
        record.update(ok=False, error=f"{type(error).__name__}: {error}",
                      trace=traceback.format_exc()[-1500:])
        print(f"{label}  ERROR {error}", flush=True)

    return record


def write_results(out_path, results):
    with open(out_path, "w") as results_file:
        json.dump(results, results_file, indent=2)

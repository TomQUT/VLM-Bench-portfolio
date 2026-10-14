# Orin AGX, session 2 (14 Oct 2026): vLLM vs ollama for Cosmos-Reason2-2B

Goal: measure how fast Cosmos-Reason2-2B answers hazard prompts on the Jetson
AGX Orin 64GB when served by vLLM instead of ollama, at 50W and at MAXN, and
decide how the final YOLO-triggered system should send video to the model.

Every number below is read from the committed logs in `data/results/`:
per-call JSON results (`orin-*.json`), console logs (`suite.log`), vLLM server
logs (`vllm_serve.log`) and tegrastats samples every 0.5 s (`power.log`,
summarised in `thermals.txt`). The Jetson's clock is not synced, so wall-clock
timestamps inside the logs can be wrong (some read 2025-07-22); the measured
durations are not affected.

## Setup

| | |
|---|---|
| Board | Jetson AGX Orin 64GB, JetPack 6 (L4T R36.4.4), CUDA 12.6 |
| Power mode | MODE_50W (GPU max 816 MHz) for everything in this file so far |
| Clips | 3 hazard clips, 10 s each, 1280x720 at 24 fps (`data/videos/`) |
| Windows | 5 frames at 2 fps (2.5 s of video), stride 1 frame, 16 windows per clip |
| Prompts | `open` (free text) and `json` (fixed schema), XML-tagged, see `vlm_bench/prompts.py` |
| Decoding | temperature 0, seed 42, max 512 new tokens, thinking off |
| ollama | `hf.co/apolo13x/Cosmos-Reason2-2B-GGUF:Q4_K_M`, ollama 0.40.2 |
| vLLM | `embedl/Cosmos-Reason2-2B-W4A16-Edge2-FlashHead` (4-bit weights + FlashHead output layer), vLLM 0.20.0 from the Jetson AI Lab pip index, flash-head 0.1.10 |

vLLM was installed with pip into a folder on the NVMe (`scripts/vllm_setup.sh`),
not in NVIDIA's container: the container image (`ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin`,
9.1 GB compressed) does not fit on the 57 GB eMMC without moving Docker's data
root, and the goal was zero system changes. The container was built on
2026-04-06 from the same Jetson AI Lab package index, so it most likely carries
the same vLLM 0.20.0 or an older one (the image does not label its version).

## Results at 50W (mean per call, 48 calls per row)

| Engine and input | Prompt | Time per call | Prefill (time to first token) | Prompt tokens | Generation | Calls hitting 512 tokens |
|---|---|---|---|---|---|---|
| ollama, 5 images | json | 12.58 s | 7.58 s | 5763 | 45.7 tok/s | - |
| ollama, 5 images | open | 10.16 s | 7.44 s | 5553 | 46.5 tok/s | - |
| vLLM eager, 5 images | json | 14.90 s | 1.75 s | 4788 | 13.5 tok/s | - |
| vLLM eager, 5 images | open | 6.97 s | 1.80 s | 4578 | 13.5 tok/s | - |
| vLLM, 5 images | json | 3.67 s | 1.66 s | 4788 | 78.2 tok/s | 3 |
| vLLM, 5 images | open | 4.69 s | 1.71 s | 4578 | 79.0 tok/s | 12 |
| vLLM, video (frames glued into a clip) | json | 3.47 s | 1.83 s | 3042 | 87.2 tok/s | 1 |
| vLLM, video (frames glued into a clip) | open | 5.31 s | 2.06 s | 2832 | 88.2 tok/s | 19 |
| **vLLM, clip (cut from the source video)** | **json** | **3.40 s** | 1.63 s | 3042 | **87.2 tok/s** | 1 |
| vLLM, clip (cut from the source video) | open | 4.68 s | 1.85 s | 2832 | 88.5 tok/s | 15 |

Sources: `orin-50w/` (ollama), `orin-vllm-flashhead-50w-eager/`,
`orin-vllm-flashhead-50w/` (images + video), `orin-vllm-flashhead-50w-clip/`.
"vLLM" without "eager" means CUDA graphs for decoding only (see decisions).

Headline: for the JSON prompt, vLLM with clip input answers in **3.4 s vs 12.6 s
for ollama (3.7x faster)**: prefill is ~4.6x faster (1.6 s vs 7.6 s) and
generation ~1.9x faster (87 vs 46 tok/s). The FlashHead model card quotes
92.2 tok/s (measured on an Orin Nano Super); we reach 87-88 tok/s at 50W.

Repeatability: rerunning the clip benchmark gave identical text on all 96
calls and the same timings to within 0.01 s on average
(`orin-vllm-flashhead-50w-clip-rep/`).

## Thermals and power at 50W

| Run | Max temp (tj) | GPU at 816 MHz | GPU busy | GPU+SoC power avg / peak | Over-current events |
|---|---|---|---|---|---|
| ollama, images | 57.8 C | 89% of the time | 83% | 13.3 W / 16.2 W | 0 |
| vLLM eager, images | 49.5 C | 16% (73% at 306 MHz) | 49% | 6.4 W / 22.2 W | 0 |
| vLLM, images + video | 54.3 C | 88% | 82% | 16.0 W / 22.2 W | 0 |
| vLLM, clip | 55.1 C | 84% | 78% | 15.6 W / 21.2 W | 0 |
| vLLM, clip (repeat) | 55.6 C | 85% | 78% | 15.6 W / 21.2 W | 0 |

No run came near thermal throttling (it starts around 99 C) and none tripped
over-current. vLLM draws ~2-3 W more on average than ollama but finishes each
call 3.7x sooner, so energy per JSON call is roughly 15.6 W x 3.4 s = 53 J vs
13.3 W x 12.6 s = 167 J for ollama (estimate from run-average power).

## Decisions and why

1. **vLLM over ollama.** Same model family at similar 4-bit precision, 3.7x
   faster per JSON call, ~3x less energy per call, no thermal or over-current
   cost at 50W.
2. **Video input, not 5 separate images.** Video mode needs ~36% fewer prompt
   tokens (3042 vs 4788) because the vision encoder merges frame pairs, and
   generation is ~11% faster. The final system is a YOLO trigger feeding a
   video stream, so the 5-image path is dropped from here on.
3. **Clip cut from the source video, not frames glued back together.** Both
   send the same 5 frames; cutting the window straight from the source MP4
   (ffmpeg, H.264) skips the PNG round trip and matches what a camera pipeline
   would hand over. Speed is the same within noise (3.40 vs 3.47 s for json).
   Both methods are kept for the MAXN comparison.
4. **CUDA graphs for decoding only (`cudagraph_mode: FULL_DECODE_ONLY`).**
   - With `--enforce-eager` (no CUDA graphs) generation fell to 13.5 tok/s.
     The GPU was only 49% busy, so the Orin's GPU governor dropped the clock
     to its minimum (306 MHz) 73% of the time, which slowed it further.
   - With vLLM's default (full CUDA graphs) the server crashed on its third
     request: `Requested more deepstack tokens than available in buffer:
     num_tokens=336 > 323` in `qwen3_vl.py`. CUDA graphs pad the image-prefill
     batch past the Qwen3-VL "deepstack" buffer (`orin-vllm-flashhead-50w-fullgraphs/`).
   - Decode-only graphs keep prefill unpadded (no crash) and give the full
     decode speedup: 78-88 tok/s, GPU at 816 MHz 84-88% of the time.
5. **No `--reasoning-parser`.** With thinking off the model writes no `<think>`
   tags, and vLLM 0.20.0's qwen3 parser then files the whole answer as
   "reasoning", leaving the answer empty (0 of 48 JSON answers parsed in the
   eager run). Without it, 45 of 48 JSON answers parse.
6. **No repetition penalty with FlashHead.** At temperature 0 the model
   sometimes repeats one sentence until the 512-token cap (mostly the open
   prompt: 15 of 48 clip calls; json: 1 of 48). ollama applies repeat_penalty
   1.1 by default, so we tried 1.1 in vLLM: output was byte-identical on all
   96 calls. FlashHead picks each token inside the model (`flash_head/flash_head.py`),
   bypassing vLLM's sampler, so sampling penalties never apply. The json
   prompt, which the trigger pipeline would use, is barely affected.
7. **temperature 0.** The model's `generation_config.json` defaults to
   temperature 0.7 / top_k 20 / top_p 0.8; every request overrides it with
   temperature 0 for repeatable verdicts (same clip -> same answer).

## Accuracy: what the current clips can and can't tell us

Scored with `python -m vlm_bench.scoring` against `labels/clips.csv`
(`docs/orin-session2/scoring_50w.csv`, per window: `scoring_50w_windows.csv`).

| Run (json prompt, 48 windows) | Accuracy | Always-"hazard" baseline | Recall | Unparsed |
|---|---|---|---|---|
| ollama, images | 0.85 | 0.88 | 0.98 | 3 |
| vLLM, images | 0.81 | 0.88 | 0.93 | 3 |
| vLLM, video | 0.85 | 0.88 | 0.98 | 1 |
| vLLM, clip | 0.85 | 0.88 | 0.98 | 1 |

- **Both engines answered "hazard present" on every window they answered.**
  All 3 clips are hazard clips; only 6 of 48 windows are labelled safe (before
  onset), so answering "yes" every time already scores 0.88. Every run sits at
  or below that line, so these clips cannot show whether the model separates
  safe from unsafe, whichever engine, input or power mode. They do show that
  vLLM + FlashHead + clip input gives the same verdicts as ollama.
- The earlier 0.91 for ollama vs 0.87 for vLLM was a scoring artefact: the
  scorer left unparsed answers out, and ollama's 3 parse failures happened to
  include 2 of the 6 safe windows. The scorer now counts an unparsed answer as
  wrong (a miss on a hazard window, a false alarm on a safe one), so every run
  is scored on the same 48 windows; `--skip-unparsed` gives the old behaviour.
- The parser now accepts a trailing comma before `}` (vLLM's FlashHead model
  wrote valid-looking JSON with one), recovering 2 of the clip run's 3 failures.
- FlashHead's answers rate almost everything "high" severity (43/45) and often
  misspell the field as `hazards_probability`; ollama spread medium/high.
- Next step before tuning prompts or settings: add hazard-free clips
  (`veo_negative_clip_prompts.md`) so accuracy can be measured at all.

## Install problems hit (pip route) and fixes

All are in `scripts/vllm_setup.sh` / `scripts/setup_orin_vllm.sh` now:

- `pip ... --progress-bar on install` fails: the option must come after `install`.
- The Jetson vLLM wheel omits dependencies it needs at runtime:
  `compressed-tensors==0.15.0.1` (4-bit models), `opencv-python-headless<5`
  (video decoding), `flash-head` (FlashHead model); `xgrammar` and `triton`
  were already handled.
- Model download from Hugging Face stalled once at 72 MB; `hf download`
  resumes it.
- `data/results/orin-vllm-w4a16-50w-install-failure/vllm_serve.log` is the
  first server start, failing with `No module named 'compressed_tensors'`.

Not pursued: NVIDIA's NGC FP8 checkpoint (`nim/nvidia/cosmos-reason2-2b:1208-fp8-static-kv8`)
returned 402 (subscription) on this account, and a forum report says FP8 on
Orin (SM 8.7) gives incoherent output in vLLM.

## Live mode (ollama, 50W, earlier in the session)

`orin-live-50w/`: each clip played in real time as a camera feed. ollama took
11-17 s per window, so only 2 windows per clip were processed and 10 of 20
frames were never seen; first correct alerts came 11-29 s after hazard onset.
vLLM's 3.4 s per clip-window would cover far more of the stream, but live mode
(`vlm_bench/live.py`) only supports ollama today.

## Reproduce

```
cd ~/LeHoangNamKhanh/VLM-Bench-orin-live
bash scripts/vllm_setup.sh                 # once: vLLM on the NVMe, HF login
bash scripts/vllm_benchmark.sh flashhead clip    # or: video, eager, full
bash scripts/vllm_compare.sh               # clip then video at the current power mode
```

Results land in `data/results/orin-vllm-flashhead-<power mode>-<options>/` with
`thermals.txt`. The code changes behind this (clip mode, decode-only graphs,
thermal report, setup fixes) are in `orin-session2-code-vs-main.patch`, a diff
against `origin/main` 09710c2, which the Orin's working copy was made from.

## Power mode: 30W vs 50W (vLLM, clip input)

30W on this board caps the GPU at 612 MHz (50W: 816 MHz), keeps the full
memory clock, and runs 8 of 12 CPU cores; changing the core count needs a
reboot, so each mode was set with `nvpmodel` and a restart.

| Run | Prompt | Time per call | Slowest | Prefill | Generation | Hit 512 | GPU+SoC avg / peak | Energy per call | Max tj | Over-current |
|---|---|---|---|---|---|---|---|---|---|---|
| 50W clip | json | **3.40 s** | 7.56 s | 1.63 s | 87.2 tok/s | 1 | 15.6 W / 21.2 W | **~53 J** | 55.1 C | 0 |
| 50W clip | open | 4.68 s | 7.78 s | 1.85 s | 88.5 tok/s | 15 | 15.6 W / 21.2 W | ~73 J | 55.1 C | 0 |
| 30W clip | json | **7.00 s** | 10.27 s | 3.67 s | 46.4 tok/s | 0 | 8.5 W / 9.7 W | **~60 J** | 52.2 C | 0 |
| 30W clip | open | 9.29 s | 14.85 s | 3.80 s | 46.7 tok/s | 17 | 8.5 W / 9.7 W | ~79 J | 52.2 C | 0 |
| 30W video (glued frames) | json | 7.25 s | 14.91 s | 3.84 s | 46.4 tok/s | 2 | 8.4 W / 9.7 W | ~61 J | 52.5 C | 0 |
| 30W video (glued frames) | open | 9.02 s | 14.96 s | 3.95 s | 46.9 tok/s | 14 | 8.4 W / 9.7 W | ~76 J | 52.5 C | 0 |
| ollama 50W (images) | json | 12.58 s | 19.93 s | 7.58 s | 45.7 tok/s | 3 | 13.3 W / 16.2 W | ~167 J | 57.8 C | 0 |

(Energy per call = run-average GPU+SoC power x mean time per call; an estimate.)

- At 30W the GPU is the bottleneck: 612 MHz for 92% of the run at 88% busy.
  Generation fell 47% (87 -> 46 tok/s) and prefill doubled (1.6 -> 3.7 s),
  more than the 25% GPU clock cut, so keeping the full memory clock did not
  protect decode speed as expected.
- 30W draws 45% less power but each call takes 2.1x longer, so energy per
  detection goes **up** (~60 J vs ~53 J). The lower mode is not more efficient.
- Accuracy is unchanged (json: clip 0.88, video 0.83 with 2 unparsed; every
  parsed window answered "hazard"), as expected: the power mode changes
  speed, not the answers.
- Clip and glued-frame video again perform the same (json 7.00 s vs 7.25 s,
  46.4 tok/s both), matching 50W (3.40 s vs 3.47 s), so the choice between
  them rests on fit with the camera pipeline, which favours clip.

**Decision: 50W.** The latency budget for a hazard alert is under ~6 s after
the trigger; in a safety system an alert that arrives late is as bad as none.
50W meets it with margin (3.4 s json, 7.6 s worst case). 30W misses it on
average (7.0 s, worst 10.3 s) and costs more energy per detection, and 15W
(GPU 408 MHz, memory clock capped too) can only be slower, so it was not run.
MAXN (GPU 1300 MHz) remains an optional ceiling measurement; earlier MAXN
ollama runs drew ~28 W on GPU+SoC and tripped over-current, which matters for
a deployed, possibly enclosed unit.

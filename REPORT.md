# VLM hazard-reasoning bench: results

Last updated 2026-10-07. Model: `qwen3.5:4b`. Hardware: RTX 3070 (8 GB) in a Ryzen 7 3700X desktop, WSL2.

## Summary

- **Three 10-second clips**, 20 frames each, 18 windows of 3 frames per clip, two prompts. That is 108 calls, and all 108 succeeded.
- **No truncation.** No call reached the 512-token cap.
- **Latency:** the JSON prompt takes about 3.1 s per call. The open prompt takes about 5 s per call, but that figure is inflated by GPU contention during the run (see Limitations).
- **Structured output:** 54 of 54 JSON answers parsed, and every one matched the schema exactly.
- **Hazard output:** the model flags a hazard on every window of two clips. On the third clip (`Edge_and_Rollover_Hazard`), it flags 8 of 18 windows, and severity is mostly `low`.
- **Not yet measured:** accuracy. There are no ground-truth labels, so none of the hazard calls here are scored.
- **Possible default label:** `proximity_to_plant` appears in 40 of 54 JSON answers. That may be a default rather than a real judgement. Check it against labels.

## 1. Setup

| Item | Value |
|---|---|
| Hardware | Ryzen 7 3700X, 32 GB DDR4-3200, RTX 3070 8 GB (driver 615.78.02) |
| Platform | WSL2, Ubuntu. Ollama 0.32.13 (native service), and the `ollama/ollama` container for the Docker run |
| Model | `qwen3.5:4b` (3.3 GB). Pre-warmed before timing |
| Clips | `Auger_to_Worker_Collision`, `Crushing_Between_Truck_and_Infrastructure`, `Edge_and_Rollover_Hazard`. Each 10.01 s |
| Windows | fps 2 gives 20 frames per clip, and window 3 with stride 1 gives 18 windows per clip |
| Prompts | `open` (free text) and `json` (fixed schema), see `vlm_bench/prompts.py` |
| Settings | `max_tokens` 512, temperature 0, seed 42 |
| Calls | 3 clips × 18 windows × 2 prompts = 108 |
| Raw results | `data/results/rtx3070/legacy/docker_3clips_qwen354b.json` |

## 2. Latency and throughput

All 108 calls.

| Prompt | calls | mean wall (s) | median | min–max | tok/s (mean) | gen tokens (mean) |
|---|---|---|---|---|---|---|
| open | 54 | 5.07 | 4.66 | 3.66–9.51 | 82.2 | 229 |
| json | 54 | 3.15 | 2.94 | 2.70–5.16 | 82.8 | 87 |

Prompt size is about 2,000 tokens per call. Prompt evaluation takes about 1 s of each call. Model load is under 0.6 s, because the model was warm.

By clip (mean wall, s):

| Clip | open | json | open gen tokens | json gen tokens |
|---|---|---|---|---|
| `Auger_to_Worker_Collision` | 4.88 | 3.14 | 199 | 90 |
| `Crushing_Between_Truck_and_Infrastructure` | 5.03 | 3.16 | 233 | 88 |
| `Edge_and_Rollover_Hazard` | 5.31 | 3.14 | 256 | 82 |

The open prompt produces about 2.5 times the tokens of the JSON prompt, so it takes about 1.6 times as long per call.

**Earlier single-clip runs** (`Auger` only, same settings):

| Run | open mean (s) | json mean (s) | json parsed |
|---|---|---|---|
| Native WSL (`data/results/rtx3070/legacy/native_single_clip.json`) | 4.78 | 3.04 | 18/18 |
| Docker (`data/results/rtx3070/legacy/docker_single_clip.json`) | 4.59 | 3.05 | 18/18 |

These two match within noise, so the Docker path adds no measurable latency for this workload.

## 3. Structured output (json prompt)

| Check | Result |
|---|---|
| Parsed as JSON | 54/54 |
| Exact schema keys | 54/54 |
| `hazard_present` = true | 44/54 (Auger 18, Crushing 18, Edge 8) |
| `severity` | high 21, medium 16, critical 3, low 14 |
| `hazard_type` | proximity_to_plant 40, caught_in_between 3, struck_by 1, none 10 |

## 4. Hazard output by clip

Severity across the 18 windows for the json prompt. Read left to right in time order. L = low, M = medium, H = high, C = critical.

| Clip | Windows 1–18 | `hazard_present` |
|---|---|---|
| Auger_to_Worker_Collision | MHHHMMMHHHHHHHHHHH | all 18 windows |
| Crushing_Between_Truck_and_Infrastructure | MMMMMMMMMMMHHHHCCC | all 18 windows |
| Edge_and_Rollover_Hazard | LLLHLLHLLLLLLLLLMH | windows 4–8 and 16–18 only |

What this shows:
- Severity rises over time on the crushing clip, from medium to critical at the end. On the auger clip it moves from medium to high early on and stays there.
- On the edge clip, the model says no hazard for windows 1–3 and 9–15. The filename suggests a hazard is present throughout, but that is unconfirmed without labels.

What it does not show:
- Whether any call is correct. This needs labelled onset times for each clip.

## 4b. Second model: `gemma4:e4b`

Same clips, windows, prompts, and settings as above, run through the Docker path on the RTX 3070 (`config/orin-docker-gemma4-e4b.yaml`). Raw results: `data/results/rtx3070/legacy/docker_3clips_gemma4_e4b.json`.

**Latency and throughput** (108 calls, 108 ok, no truncation)

| Prompt | mean wall (s) | median | min–max | tok/s (mean) | gen tokens (mean) |
|---|---|---|---|---|---|
| open | 1.60 | 1.38 | 0.52–4.04 | 127.0 | 35 |
| json | 1.89 | 1.73 | 1.01–4.63 | 159.6 | 100 |

Compared with qwen3.5:4b (section 2), E4B is about twice as fast per call on both prompts. Its open answers are much shorter, about 35 tokens against 229.

**Structured output (json prompt):** 54/54 parsed, 54/54 exact schema keys.

**Hazard output, json prompt** (same key as section 4)

| Clip | Windows 1–18 (`gemma4:e4b`) | `hazard_present` | qwen3.5:4b `hazard_present` |
|---|---|---|---|
| Auger_to_Worker_Collision | LLLLMMMMMHHHHHHLHM | 13/18 | 18/18 |
| Crushing_Between_Truck_and_Infrastructure | LLLLLLLLLLLLLMLMHH | 4/18 | 18/18 |
| Edge_and_Rollover_Hazard | LLLMLMLLLLLLLLLLLL | 5/18 | 8/18 |
| **Total** | | **22/54** | **44/54** |

Totals: `hazard_type` none 35, proximity_to_plant 18, struck_by 1. Severity: low 35, medium 10, high 9.

What this shows:
- E4B is much more conservative. It flags a hazard on fewer than half the windows, and on the crushing clip it stays at `low` for 14 of 18 windows.
- Its open-prompt reasoning is still usable. For example, on crushing window 17 it writes that the worker is "positioned extremely close to the operating mechanism" and rates the hazard high.

What it does not show:
- Which model is right. Neither model has been scored against labels, so the difference could be either model being wrong. Hazard-onset labels are needed to settle this, and they are the next step.

**Context check.** The earlier gemma run used ollama's default context. It was rerun with `num_ctx` fixed at 8192 (`data/results/rtx3070/legacy/docker_3clips_gemma4_e4b_ctx8192.json`). All 108 responses are identical to the default run, and latency is unchanged. The default context was not limiting gemma, and more context does not change its answers.

## 4c. Cosmos-Reason2-2B (community Q4_K_M GGUF, via ollama)

Same clips, windows, prompts, and settings as above, on the RTX 3070, `num_ctx` 8192. Raw results: `data/results/rtx3070/legacy/docker_3clips_cosmos_reason2_2b.json`. The model is a quantised community build, so it is not NVIDIA's official checkpoint.

**Latency and throughput** (108 calls, 108 ok)

| Prompt | median (s) | mean (s) | min–max | tok/s (median) | gen tokens (median, max) |
|---|---|---|---|---|---|
| open | 2.25 | 2.59 | 1.28–6.73 | 174 | 56, 315 |
| json | 2.38 | 2.63 | 2.11–5.68 | 175 | 118, 512 |

No call finished within 1 s. Prompt processing is about 1.1 s per call.

**Structured output (json prompt):** 52/54 parsed. The two failures are a fenced answer that hit the 512-token cap, and one that stopped early.

**Severity per window** (json prompt, time order, `x` = unparsed)

```
Auger     MMMMMMMMMMMMMMxMMH
Crushing  MMMMMMMMMMMMMMMMMM
Edge      MxMMMMMMHMHxHHMMHH
```

Across the 54 windows: `hazard_present` true 51, severity medium 44, high 7, and no low or critical. The model rarely goes below medium, which makes it a sensitive but unspecific flagger. There are no labels yet, so none of this is scored.

## 4d. Cosmos 3 Edge (Google Colab, single NVIDIA T4)

Run from the notebook, not on the 3070. The reasoner tower is loaded in transformers in bf16 (`COSMOS_EDGE_NPRED` above 1,024 tokens). Raw results: `colab_t4_cosmos_edge_results.json`. The file records no hardware, so the T4 is from the run notes.

**Setup:** one clip, `Crushing_Between_Truck_and_Infrastructure`, 18 windows, both prompts, 36 calls, 36 ok. Peak GPU memory 6.96 GB.

**Latency and throughput**

| Prompt | median (s) | mean (s) | min–max | tok/s (median) | gen tokens (median, max) |
|---|---|---|---|---|---|
| open | 37.0 | 44.5 | 19.2–113.1 | 13.1 | 486, 1,755 |
| json | 39.9 | 58.2 | 29.1–104.8 | 13.5 | 538, 1,616 |

Eight calls produced 1,024 or more tokens, so the output cap was higher than 1,024. The longest answer was 1,755 tokens, which suggests 2,048 was in use.

**Output.** Each answer is a reasoning block followed by the JSON. The reasoning takes most of the tokens. The JSON parses once you read only the text after `</think>`, giving 18/18 valid, schema-exact answers. The parser in REPORT section 3 reads the whole response and would fail on these, so this needs handling in the pipeline before any Cosmos 3 Edge run is trusted.

**Severity per window** (json prompt, `?` = no valid severity)

```
Crushing  ?MLMLMMLLLMHHCCHCC
```

Across the 18 windows: `hazard_present` true 14, severity low 5, medium 5, high 3, critical 4. This is the only model here to reach critical. Not scored against labels.

**Comparison caveats.** This is transformers on a T4, not vLLM on an Orin. NVIDIA's 44 tok/s figure for Cosmos 3 Edge (BF16, Orin AGX 64 GB) is a different setup, so the two cannot be compared directly.

## 4e. Clean-state test suite, RTX 3070 (all four models)

Current reference. Each model ran after an Ollama restart, with frames re-extracted and a blank warm-up frame, so no cached state carried over. Prompt processing was 0.9 to 1.4 s on every call. Sections 4 to 4d predate the warm-up fix and the severity guide, so use this section for comparison.

This run uses the JSON prompt with a `<severity_guide>` block. Before the guide, the same XML prompt rated a worker between an auger and a wall as medium and stable. Raw results: `data/results/rtx3070/{qwen35-2b,qwen35-4b,cosmos-reason2-2b,cosmos-edge}.json`.

Every model: 3 clips, 18 windows, both prompts, 108 calls, `num_ctx` 8192.

**Latency (per call, seconds)**

| Model | open median | open mean | json median | json mean |
|---|---|---|---|---|
| Cosmos Reason 2 2B (Q4 GGUF) | 2.09 | 2.54 | 2.35 | 2.58 |
| qwen3.5:2b | 3.13 | 3.48 | 2.03 | 2.27 |
| qwen3.5:4b | 4.93 | 5.30 | 3.01 | 3.20 |
| Cosmos 3 Edge (bf16, transformers) | 34.9 | 37.7 | 27.5 | 33.1 |

No model answers within 1 s per call.

**Structured output and severity (json prompt, 54 windows per model)**

| Model | Parsed | Hazard flagged | Severity mix |
|---|---|---|---|
| qwen3.5:2b | 54 | 35 | low 19, medium 23, high 12 |
| Cosmos Reason 2 2B | 54 | 54 | low 5, medium 38, high 3 |
| qwen3.5:4b | 48 | 41 | low 13, medium 5, high 27, critical 3 |
| Cosmos 3 Edge | 52 | 42 | low 15, medium 18, high 8, critical 11 |

Failures:
- **qwen3.5:4b (6 unparsed):** all on the Edge clip. The answer stops after `"severity": "low"`, with no rationale and no closing brace, at about 80 tokens. This is not the token cap. It's an early stop in the JSON, and the parser can't recover it.
- **Cosmos 3 Edge (2 unparsed):** one answer hit the 2,048-token cap, and one didn't parse.

**Per-window severity** (json prompt, time order; `x` = unparsed, `?` = no valid severity)

```
Crushing clip
  qwen3.5:2b        MMMMMMMMMMMHHHHHHH
  qwen3.5:4b        MMHHHHHMMLMHHHHCCC
  Cosmos Reason 2   MMMMMMMMMMMMMMMMHH
  Cosmos 3 Edge     MMHCMLCCMMCHCCCHCH

Auger clip
  qwen3.5:2b        LMMMMMMMMMMHMMHHHH
  qwen3.5:4b        HHHHHHHHHHHHHHHHHH
  Cosmos Reason 2   MMMMMMMMMMMMHMMMMM
  Cosmos 3 Edge     HCMMHMLLMLMHHMMMCM
```

**What this does and does not show**
- Speed: the 2B-to-4B models answer in about 2 to 5 s per call on the 3070. Cosmos 3 Edge takes about 30 s.
- Sensitivity: Cosmos Reason 2 flags almost every window, the two qwen models sit in the middle, and Cosmos 3 Edge is the only one that uses critical often. Without labelled onsets, none of this is scored.
- The guide moved qwen3.5:4b on the Auger clip from mixed to high throughout, which matches the visible hazard. That is evidence the prompt matters, not evidence of accuracy.

## 5. Runs and reproducibility

| Run | Clips | Runtime | Results file |
|---|---|---|---|
| This report | 3 | Docker, `ollama` sidecar on GPU | `data/results/rtx3070/legacy/docker_3clips_qwen354b.json` |
| Native, single clip | 1 | Host ollama, GPU | `data/results/rtx3070/legacy/native_single_clip.json` |
| Docker, single clip | 1 | Docker, GPU | `data/results/rtx3070/legacy/docker_single_clip.json` |

Commands:

```bash
docker compose up -d ollama
docker compose run --rm vlm-bench run --config config/orin-docker.yaml \
  --videos /data/videos --out window_results_3videos.json
```

## 6. Limitations

- **No ground truth.** Accuracy, false alarms, and missed hazards are not measured. The rubric and onset labels are still to be made.
- **GPU contention during the 3-clip run.** A native benchmark attempt started earlier left a host ollama runner loaded. For about the first 54 calls, that runner shared the GPU, which inflated the latency numbers. I unloaded it before the JSON calls. JSON calls after that point took 3.1 s, the same as the clean runs. The open-prompt numbers above should be read as an upper bound.
- **One window size and one stride.** Only 3-frame windows with stride 1 were run. The proposal's sweep of 1, 4, and 8 frames has not been done.
- **Four short clips in total.** These are 10 s clips from the same kind of camera and scene. The results don't generalise beyond them.
- **Not on the target board.** These runs are on a desktop RTX 3070. The Orin AGX has not been tested.

## 7. Earlier results: RTX 3050, single frame, 4 models

These runs used the earlier single-frame bench: five frames, one frame per call, four models. They predate the windowed pipeline, so compare them with the sections above only in broad terms. The full transcripts were in this file before the rewrite, and are in git history at commit `1a3c8c9`.

**Latency and throughput** (RTX 3050 Laptop, 4 GB VRAM, models pre-warmed)

| Model | prompt | mean wall (s) | median | min–max | prompt tok | gen tok (mean) | tok/s | truncated |
|---|---|---|---|---|---|---|---|---|
| `minicpm-v4.6:latest` | open | 12.1 | 12.1 | 12.0–12.2 | 541 | 106 | 118.0 | 0/5 |
| `minicpm-v4.6:latest` | json | 11.7 | 11.8 | 11.5–11.8 | 593 | 70 | 120.5 | 0/5 |
| `gemma4:e2b` | open | 2.9 | 2.8 | 2.8–2.9 | 345 | 72 | 45.2 | 0/5 |
| `gemma4:e2b` | json | 3.3 | 3.4 | 3.3–3.4 | 405 | 94 | 45.2 | 0/5 |
| `qwen3.5:4b` | open | 22.3 | 20.7 | 17.9–28.1 | 1004 | 196 | 10.1 | 0/5 |
| `qwen3.5:4b` | json | 9.9 | 9.9 | 9.2–10.3 | 1056 | 79 | 11.4 | 0/5 |
| `qwen3-vl:4b` | open | 124.6 | 142.0 | 48.0–146.0 | 1151 | 950 | 7.8 | 3/5 |
| `qwen3-vl:4b` | json | 46.8 | 46.1 | 35.6–58.7 | 1207 | 377 | 8.3 | 0/5 |

**Hazard-concept coverage, open prompt** (fraction of 5 frames, response channel only)

| Model | EMPTY out | person on foot | heavy plant | proximity | crush between | struck by | blind spot | wall face | urgent | ppe hallucination |
|---|---|---|---|---|---|---|---|---|---|---|
| `minicpm-v4.6:latest` | 0/5 | 5/5 | 5/5 | 5/5 | 2/5 | 5/5 | 0/5 | 3/5 | 5/5 | 0/5 |
| `gemma4:e2b` | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 0/5 | 5/5 | 0/5 |
| `qwen3.5:4b` | 0/5 | 5/5 | 5/5 | 5/5 | 5/5 | 5/5 | 0/5 | 3/5 | 5/5 | 0/5 |
| `qwen3-vl:4b` | 3/5 | 2/5 | 1/5 | 1/5 | 1/5 | 0/5 | 0/5 | 1/5 | 2/5 | 0/5 |

All five frames show correct PPE, so any `ppe hallucination` hit is a false positive. `EMPTY out` means the model returned nothing.

**Structured output (json prompt)**

| Model | parsed | schema keys OK | hazard_present = true | hazard_type values | severity values |
|---|---|---|---|---|---|
| `minicpm-v4.6:latest` | 5/5 | 5/5 | 5/5 | proximity_to_plant | medium |
| `gemma4:e2b` | 5/5 | 5/5 | 1/5 | none, proximity_to_plant | low, medium |
| `qwen3.5:4b` | 5/5 | 5/5 | 5/5 | proximity_to_plant | high |
| `qwen3-vl:4b` | 5/5 | 5/5 | 5/5 | proximity_to_plant, struck_by | medium |

**Notes from that run**
- `qwen3-vl:4b` needed 1100 output tokens, not 512. Its open-prompt responses ran past 512 on 3 of 5 frames.
- `gemma4:e2b` gave no hazard for most frames, which is the failure that set up the context-blindness finding in the proposal.

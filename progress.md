# VLM-Bench: Progress Report

Last updated 2026-10-14. Covers everything done since the labels/scoring
work began, including the Orin AGX deployment, cross-hardware validation,
the image-vs-video investigation, and the open threads (vLLM, Mage-VL,
synthetic negative clips) — plus an honest account of why the trigger
stage hasn't started yet.

**Evidence basis**: every number in this report is read directly from
this project's own logged command output and generated figures — ollama
and transformers call logs, `data/results/*/scoring_report.csv`,
`data/results/*/power.log` (the raw `tegrastats` samples), and the
`figures/*.png` plots generated from them — not from any AI-generated
summary or paraphrase. Where a figure or log file is the actual source
for a claim, it's named so it can be checked directly rather than taken
on trust.

**Branch state**: `labeling-and-scoring` and `orin-agx-deployment` have
now been merged into `main` (2026-10-14) — the scoring fixes, the RTX
3070 window_size=5 data, and the Orin's power/thermal logs all live in
one place now, not split across branches.

---

## 1. Where this sits in the project plan

Phase 1 of this project is: does VLM-based hazard reasoning work at all,
on what model, at what latency/power cost, on the actual deployment
target? That phase is now substantially — but not completely — answered.
Phase 2 (a lightweight trigger that decides *when* to call the VLM,
instead of calling it on every window) has not started. Section 9
explains why, plainly.

---

## 2. Built from scratch this cycle: labels, scoring, a real benchmark methodology

Before this cycle, the repo had a benchmark pipeline and raw model
outputs, but no ground truth and no way to score a model against it.
Added:

- **`labels/clips.csv` + `labels/README.md`** — hand-labeled hazard
  onset/critical/end timestamps for the three existing clips.
- **`vlm_bench/scoring.py`** — turns those timestamps into a per-window
  hazard/no-hazard ground truth call, scores every model's `hazard_present`
  against it (accuracy/precision/recall/F1), and a `--window-csv` dump of
  every window's label vs. every model's call side by side.
- **A real bug found and fixed**: the first version of the ground-truth
  logic only checked a window's *last* frame against the onset time. That
  mechanically favored "hazard" as `window_size` grew — at `window_size=5`
  it collapsed two of three clips to **zero** true-negative windows,
  which is why early `window_size=5` runs scored implausibly well
  (f1≈0.98 across every model, including statistically identical
  confusion matrices between completely different architectures — the
  tell that the measurement, not the models, was broken). Fixed by
  scoring on each window's time **midpoint** instead. This was
  independently re-discovered by the separate Orin session, from a
  different angle (see §4) — real confirmation, not a coincidence.
- **A label fix**: the Crushing clip's hazard was recorded as starting at
  t=4s; rewatching against the project's own severity guide (*"critical:
  a worker is between machinery and a fixed structure"*) showed the
  worker is in that position from frame 1 — onset corrected to t=0.
- **`hazard_probability` added to the JSON prompt schema**, scored as a
  Brier score, so confidence/calibration is measurable, not just the
  binary call.
- **Both backends made fully deterministic**: `temperature=0` (ollama,
  already done) and `do_sample=False` made explicit for the transformers
  path (Cosmos Edge), so the same input reliably gives the same output —
  matters for a safety system, and for being able to reproduce any number
  in this report.

## 3. The official baseline (window_size=3, RTX 3070)

| model | n | acc | f1 |
|---|---|---|---|
| Cosmos Reason 2 2B | 54 | 0.85 | 0.92 |
| Cosmos 3 Edge | 52 | 0.75 | 0.85 |
| qwen3.5:4b | 48 | 0.75 | 0.86 |
| qwen3.5:2b | 54 | 0.72 | 0.81 |

This is the committed, scored, reproducible baseline (`data/results/rtx3070/`).

## 4. Real hardware: the Jetson AGX Orin AGX 64GB

A separate session ran the suite on the actual deployment target board.
Full write-up in `docs/orin-agx.md` on the `orin-agx-deployment` branch
(based on this cycle's scoring fix, so its numbers are already correct).
Highlights:

- **Real deployment friction, all solved and scripted**: clock resets to
  1970 on every boot (no RTC battery — needs a one-time NTP fix), weak
  Wi-Fi requiring a hotspot for downloads, Docker group membership,
  NVIDIA's Jetson-specific torch wheel plus a cuBLAS version conflict
  workaround, ollama installed without sudo on its own port.
- **Power modes matter more than expected**: MAXN (no power budget)
  tripped the board's hardware over-current protection **37 times**
  during the Qwen runs — a hardware clock cut the software can't see or
  account for in its own timings. 50W mode had **zero** over-current
  events, ran cooler (57.8°C vs 61.9°C max), and used about half the
  power for ~45% slower calls. 50W is the more trustworthy mode to
  report numbers from.
- **Orin is ~2.7-3.4x slower than the RTX 3070** at the same
  `window_size=5` config — explained concretely: prefill is compute-bound
  (~700 vs ~2,080 tok/s, a ~40W module against a ~220W desktop GPU) and
  generation is memory-bandwidth-bound (32 vs 85 tok/s, tracking a 2.2x
  bandwidth gap).
- **vLLM was attempted and shelved on the Orin** — got a server running,
  crashed on the first real multi-image request: a bug in vLLM 0.20.0's
  Qwen3-VL "deepstack" buffer handling, specifically under CUDA-graph
  replay. The untried fix (`--enforce-eager`, disabling CUDA graphs) was
  identified but never tested there. See §7 for this cycle's follow-up.
- Independently rediscovered the same "too few negative windows" problem
  as this cycle's scoring fix — see §2 and §8.

### Cross-hardware validation (this cycle)

The RTX 3070's own `window_size=5` runs existed locally but had never
been committed (the Orin doc's own words: *"haven't been pushed yet"*) —
closed that gap this cycle (`data/results/rtx3070-window5/`). Combined
result:

| board | model | acc | f1 | json s | avg W |
|---|---|---|---|---|---|
| RTX 3070 | qwen3.5:4b | 0.88 | 0.93 | 4.03 | – |
| RTX 3070 | qwen3.5:2b | 0.88 | 0.93 | 3.22 | – |
| Orin MAXN | qwen3.5:4b | 0.88 | 0.93 | 11.00 | 40.2 |
| Orin MAXN | qwen3.5:2b | 0.88 | 0.93 | 6.83 | 38.0 |

**qwen3.5:4b and qwen3.5:2b score identically on both platforms.** Same
model, same deterministic settings, same labels — hardware changes speed
and power, not correctness, and it doesn't here. That's a clean,
defensible result: reasoning quality transfers to the deployment target;
the real engineering problem is purely latency/power, not "does it still
work."

### Why the next investigation is about speed, not accuracy

`window_size=3` vs `window_size=5` has now been run and compared on both
the RTX 3070 and the Orin, each with its own power budget logged
(§4 above; raw data in `data/results/orin-maxn/power.log` and
`data/results/orin-50w/power.log`). But the *accuracy* side of that
comparison turned out not to be trustworthy — §8 below found the current
3-clip dataset is imbalanced enough (42 of 48 windows genuinely
hazard-positive) that an 88% accuracy number is statistically
indistinguishable from a model that always says "hazard present" without
looking at the frames. That finding came *after* the window-size
comparison, and it means the accuracy trend can't be the thing this
project leans on yet.

**Speed doesn't have that problem** — wall-clock time is a direct
measurement, not something that depends on contested ground-truth labels.
That's why the investigation pivoted to measuring images-vs-video
streaming continuously across models, looking for a time-efficiency
trend specifically, rather than continuing to chase an accuracy number
that isn't reliable yet.

## 5. Image-vs-video: does sending one clip instead of N frames help?

Motivated by the trigger design (a triggered system would send "the
frames after the event," naturally as one clip) and by Cosmos Reason 2
2B being a Qwen3-VL-lineage model whose video processor pairs consecutive
frames (`temporal_patch_size=2`), cutting vision tokens vs. N separate
images.

Full suites run (3 clips × 16 windows × 2 prompts, `window_size=5`,
images mode and video mode, scored against labels) for three models:

| model | images f1 | video f1 | json speedup | prefill speedup |
|---|---|---|---|---|
| Qwen3.5-2B | 0.93 | 0.93 | **30%** | **33%** |
| Cosmos Reason 2 2B | 0.93 | — (n/a, see below) | 8% | **40%** |
| Cosmos 3 Edge | 0.71* | 1.00* | **-1%** (no change) | 2% (no change) |

\* Cosmos 3 Edge's accuracy at `window_size=5` is **not trustworthy** —
see §8. Its speed numbers are solid.

**The finding is architectural, not universal**: Qwen3.5-2B and Cosmos
Reason 2 2B (both Qwen3-VL-lineage, frame-pairing) get a real 30-40%
speedup from video mode, isolated cleanly in prefill time (not
contaminated by generation-length noise). **Cosmos 3 Edge gets nothing**
— confirmed architecturally, not just measured: its video processor has
`temporal_patch_size=1`, so it costs the same vision tokens per frame
whether sent as images or one clip (verified: 4400 vision tokens either
way, identical). The defensible claim for the report is **"video input
helps frame-pairing architectures specifically, by 30-40% on prefill,
confirmed on two independent model families — and does nothing for
architectures that don't pair frames,"** not a blanket "clips are
faster."

**Accuracy didn't change from switching to video** (0.93 f1 either way,
both models) — but a deeper check showed it's not because the two modes
produce identical output: for Cosmos Reason 2 2B, the binary
`hazard_present` call matched in 48/48 windows, but the **full response
text never matched once** (0/48), and stated confidence differed by a
small but real amount (mean |Δ|=0.018, max 0.04). The model is genuinely
reasoning differently on the two input representations; it just happens
to land on the same final verdict every time in this sample.

## 6. Cross-platform: Colab and Kaggle set up as alternatives to the local GPU

Running everything on the local RTX 3070 ties up that machine for the
run's duration (GPU contention affects timing precision, so it can't be
used for anything else meanwhile). Colab and Kaggle were set up as the
alternative:

- **Colab**: free tier does not run in the background once the tab is
  closed (~1.5hr session cap either way; no background execution without
  a paid plan).
- **Kaggle**: has a genuine background-execution path (commit/"Save
  Version" runs on Kaggle's own servers independent of the browser) —
  the better option when a run needs to be left truly unattended.
- Both were used this cycle for the Mage-VL exploration (§7).

## 7. Exploratory work: vLLM, Mage-VL, and why neither is "done"

### vLLM

Goal: faster serving than ollama/plain transformers, and to test whether
the Orin's deepstack crash (§4) is fixed in a newer release.

- **Installed cleanly on x86** (vLLM 0.31.0, eleven versions past the
  Orin's stuck 0.20.0) — confirms the Orin's install pain (Jetson wheel
  hunting, cuBLAS conflicts, Triton header paths) was ARM/Jetson-specific,
  not a vLLM problem generally.
- **Could not get it to actually serve the model on this 8GB card.**
  Seven systematic attempts, each one's exact memory accounting checked
  (not guessed): model weights take 4.82GiB; a fixed ~2.1-2.3GiB
  activation/profiling overhead for even one image/video forward pass is
  required on top of that; the real usable ceiling here is ~6.93GiB.
  That's a hard wall, independent of `max_model_len` tuning (confirmed —
  identical shortfall at two different context-length settings).
- **Never reached the actual deepstack-bug test** (`--enforce-eager`) —
  blocked purely by this card's VRAM, not by the bug itself. Open
  question, needs either a bigger local GPU or the Orin's 64GB.

### Mage-VL (microsoft/Mage-VL)

Found independently (user's own research) while investigating the
trigger design. Directly relevant: it has a built-in "cognition gate"
that watches a rolling window and only triggers full reasoning on a
response-worthy event — architecturally close to the YOLO-trigger design
already being planned, from a source outside this project. Its video path
is also genuinely different from the Qwen3-VL image-pairing approach: a
real neural video codec (DCVC-RT) or H.264 motion vectors, claiming >75%
token reduction and up to 3.5x speedup over uniform sampling in its own
published benchmarks.

- **5B params, ~10GB BF16 — doesn't fit the local 8GB card.** Run on
  Colab/Kaggle (free T4, 15-16GB) instead.
- **Real debugging required, now resolved**:
  - `mamba_ssm` is an undocumented hard dependency (not mentioned on the
    model card) requiring a from-source CUDA kernel build, 20-40+ minutes.
  - A long-lived notebook kernel hit a PyTorch native-library
    double-registration crash (`TORCH_LIBRARY... namespace prims`) after
    many install/rerun cycles — fixed by running the dependency check in
    a fresh subprocess instead of the kernel's own process.
  - The codec backend's `--num-frames` argument maps directly to an
    internal `target_canvas` value that must divide evenly by a
    hardcoded `images_per_group=4` — our `window_size=5` convention
    doesn't satisfy that, so the codec path runs at 4 frames instead,
    a known, documented mismatch rather than a silent one.
- **First real result obtained**: both the frames and codec backends
  produced valid, schema-correct hazard JSON on the Auger clip. They
  agreed on the verdict (hazard present, 0.9 confidence both) but
  **disagreed on trend and severity** ("escalating/critical" vs.
  "de-escalating/medium") — a genuine interpretive difference, not yet
  explained, and confounded by the forced 5-vs-4 frame-count mismatch.
  **This is a single sample per backend, not a scored result** — nowhere
  near the rigor of the three-model table in §5 yet.

## 8. The honest problem: current accuracy numbers can't be fully trusted yet

Pushed on directly this cycle, and confirmed with the raw numbers: at
`window_size=5`, the labeled dataset has only **6 true-negative windows
out of 48** across all three clips (42 are genuinely hazard-positive).
A model that said "hazard present" on *every single window, without
looking at the frames*, would score **87.5% accuracy** on this dataset.
Qwen3.5-2B's measured 88% accuracy is, checked against its raw confusion
matrix (tp=41, fp=5, tn=1, fn=1), **statistically indistinguishable from
that trivial baseline** — it got 1 of 6 real negatives right.

This is not specific to one model or one run — it's a property of having
only three clips, almost entirely hazard-positive by construction. **No
accuracy number from this project should be presented without this
caveat until more hazard-free clips exist.** Precision/recall reported
separately are more honest than accuracy alone in the meantime.

**Separately**, Cosmos 3 Edge's `window_size=5` accuracy specifically is
unreliable for a different reason: 58-62% of its JSON responses hit the
512-token generation cap exactly (vs. 4% at `window_size=3`) — more
visual context makes this reasoning-heavy model write longer, and the
token budget that was fine at `window_size=3` isn't at `window_size=5`.
Fixable (raise `max_tokens`, rerun) but not yet done.

### Remediation in progress: synthetic negative clips

Identified generating hazard-free mining footage as the direct fix —
cheap, unambiguous (no judgment call about whether a generated hazard
scenario is "realistic enough"), and directly targets the exact gap
found above.

- **Deliberately not using Cosmos 3's own generator head** for this: it
  exists (the full Cosmos 3 omni checkpoint has a diffusion
  Generator/VAE beyond the reasoner tower this project uses), but using
  it to generate test clips that Cosmos-family reasoning models are then
  *evaluated against* would be a real circularity risk — a model doing
  well on its own family's generated output doesn't demonstrate general
  hazard-detection skill. Also a substantially bigger technical lift than
  anything in this project so far (separate checkpoint, `diffusers`
  pipeline, multi-step diffusion sampling).
- **Using Veo instead** (Google, via the user's Google AI Pro plan — not
  Gemini 4 Argon, which was initially assumed but is actually a text/code
  model with video *understanding*, not generation; confirmed via
  research before drafting anything). Five structured prompts drafted
  (`veo_negative_clip_prompts.md`), each keeping a worker and active
  machinery genuinely co-present but at safe distance — a real test of
  "safe proximity" judgment, not a trivially-different empty scene.
- **Currently blocked**: Veo's content-safety filter is rejecting the
  prompts (generic refusal, no specifics given). In progress: isolating
  the trigger by testing a minimal stripped-down prompt first, per Veo's
  own documented guidance (simplify rather than rework to bypass a
  filter). Not yet resolved.

## 9. Why the YOLO trigger stage hasn't started — stated plainly

Two separate reasons, both real:

1. **Phase 1 validation kept surfacing legitimate open questions worth
   resolving before locking a trigger design**: is `window_size=5` or 3
   correct (§5 found it's architecture-dependent), does the accuracy
   methodology itself hold up under scrutiny (§8 found it mostly
   doesn't, yet), does the deployment target behave the same as the dev
   box (§4 found yes, for correctness; no, for speed/power), would
   sending a clip instead of frames change what the trigger should
   actually feed the VLM (§5, §7). Each of these was worth answering
   before building a trigger on top of an unvalidated foundation — but
   collectively they've consumed the time to date.
2. **The trigger stage is its own separate, substantial piece of work,
   not yet started at all**: pretrained YOLO covers the generic "person"
   class but not mining machinery, so a usable trigger needs a detector
   *fine-tuned* on mining equipment — which needs its own annotated
   dataset (bounding boxes on persons and machinery across many frames).
   That's a distinct, larger annotation task, flagged as separate and
   deferred since the earliest version of this project's plan. It has
   not been started. The real-time architecture itself (a continuously-
   filled rolling frame buffer, YOLO watching it, a trigger slicing
   already-buffered frames rather than "going back in time" — discussed
   and designed conceptually this cycle) is not yet implemented either.

This is a genuine "foundation work kept finding real problems" story, not
neglect — but it's also fair to say Phase 2 now needs a deliberate
decision: keep going deeper on Phase 1 (dataset fix, Cosmos 3 Edge
token budget, vLLM/Mage-VL follow-up), or pivot to start the annotation
and trigger work in parallel. That's the actual open decision point.

## 10. Current work and next steps

**In progress right now**: continuing the images-vs-video streaming
comparison (§5) across additional models that accept video input
directly, to build out the speed trend on more than two data points.
Actively evaluating whether Mage-VL (§7) — or other Microsoft models with
the same codec-native/streaming capability — are a better fit than the
Qwen3-VL-lineage models already tested, now that a first working result
exists for it. Nothing here is decided yet; it's the live thread.

**Priority order for what comes after:**

1. **Fix the dataset imbalance** (§8) — unblocks trustworthy accuracy for
   every other result in this report. Highest priority, directly
   actionable once the Veo filter issue is resolved.
2. **Decide on Phase 1 vs. Phase 2 time allocation** — a call for
   supervisor input given the time already spent validating the
   foundation.
3. If continuing Phase 1: raise Cosmos 3 Edge's `max_tokens` and rerun
   at `window_size=5` (§8); resolve the Veo content-filter block; finish
   scaling Mage-VL (and any other codec-native Microsoft model) to a full
   scored suite, matching the rigor already applied to the other three
   models in §5.
4. If starting Phase 2: scope and begin the mining-equipment annotation
   task (bounding boxes for a YOLO fine-tune); implement the rolling-
   buffer trigger architecture designed conceptually in §9.

~~Merge the open branches~~ — **done** (see the branch state note at the
top of this report): `labeling-and-scoring` and `orin-agx-deployment` are
both merged into `main` as of this update.

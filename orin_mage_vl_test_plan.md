# Mage-VL on the Jetson AGX Orin: test plan

Goal: measure, on the Orin, the two numbers that matter for deployment:
1. **Detection time:** seconds from hazard onset in a live feed to the alert (target ≤ 5 s).
2. **Accuracy:** windows correct, false alerts, missed hazards.

Power, temperature, and over-current events are logged alongside every run, the same way as the earlier Orin runs.

## What the existing Orin logs tell us

| Fact | Source |
|---|---|
| Jetson AGX Orin 64GB, JetPack R36.4.4, CUDA 12.6, 12 CPU cores, 62.8 GB RAM | `orin-vllm-attempt/*.env.md` |
| `.venv`: Python 3.10, torch 2.10.0 (jetson-ai-lab jp6/cu126 index), transformers 5.19.0. Mage needs torch ≥ 2.9 and transformers ≥ 5.7, so this torch is fine | `setup.log`, `env.md`, `scripts/setup_orin.sh` |
| **Disk: 7.3 GB free of 57 GB** at the last snapshot. The Mage-VL checkpoint is **10.8 GB**, so it won't fit as things stand | `env.md`; HF API |
| vLLM was holding ~40 GB of RAM at that snapshot (`--gpu-memory-utilization 0.5`). It must be stopped before Mage runs | `env.md` |
| MAXN (GPU 1.30 GHz): qwen3.5:4b drew GPU_SOC mean 28.3 W / max 31.1 W, three rails max 45.5 W, tj max 61.9 °C, **37 over-current events** | `orin-maxn/power.log` |
| 50W (GPU 816 MHz): Cosmos Reason 2 2B drew GPU_SOC mean 13.3 W / max 16.2 W, tj max 57.8 °C, **0 over-current events** | `orin-50w/power.log` |
| The fan was at pwm 255 (100%) in both runs | `env.md` |
| `scripts/power_log.sh` tags each tegrastats line by matching a running `vlm-bench run --out <name>`. A Mage run won't match, so every line would be tagged `idle` | `scripts/power_log.sh` |

Reference for Mage-VL itself (Kaggle T4, 2s segments at 150k px): peak memory 12.2–13.1 GB, 14–22 s per segment for the full JSON (`data/results/kaggle-t4x2/`). The Orin's 64 GB of shared memory holds that easily. Speed on the Orin is unknown until it's measured.

## Phase 0: pre-flight (about 15 min)

- [ ] Free at least 25 GB of disk (checkpoint 10.8 GB + mamba build + segment caches). Candidates: `ollama rm` the models already benchmarked, the old HF cache revisions, and `.venv-vllm` (vLLM is parked).
- [ ] Stop vLLM and ollama: `pkill -f "vllm serve"`, `systemctl stop ollama` (or kill the native server).
- [ ] Set the power mode with `sudo nvpmodel -m <id>`; start with **50W**, the mode that had 0 over-current events.
- [ ] `scripts/snapshot_env.sh` → save as `data/results/orin-mage/env.md`.

## Phase 1: install (30–60 min, mostly compiling)

Use a separate `.venv-mage` so the working benchmark `.venv` stays untouched.

```bash
python3 -m venv .venv-mage && source .venv-mage/bin/activate
pip install "torch==2.10.0" "torchvision==0.25.0" --index-url https://pypi.jetson-ai-lab.io/jp6/cu126
pip install --no-deps "nvidia-cudss-cu12==0.7.1.6"     # same fix as setup_orin.sh
pip install "transformers>=5.7" accelerate safetensors huggingface_hub opencv-python scipy moviepy\<2 codec-video-prep
pip install packaging ninja wheel setuptools
TORCH_CUDA_ARCH_LIST=8.7 MAX_JOBS=8 pip install --no-build-isolation mamba_ssm   # sm_87 = Orin
```

Known risks, each checked on its own:

| Package | Risk on aarch64/Jetson | Fallback |
|---|---|---|
| `mamba_ssm` | No prebuilt wheel; source build. Kaggle took 20–40 min on x86 | Try the jetson-ai-lab index first; else the source build above |
| `decord` | Usually no aarch64 wheel on PyPI | The upstream script only uses it for the clip length; patch that to cv2 (one line) |
| `codec-video-prep` and the DCVC-RT neural codec (has CUDA extensions) | Unknown on aarch64 | If the neural codec won't build, the processor also supports H.264 motion-vector codec input; record which one ran |
| `flash-attn` | Long build | Not needed; we already run `--attn_impl sdpa` |

- [ ] Check: `python -c "import mamba_ssm, torch; print(torch.cuda.is_available())"` in a **subprocess**, same as on Kaggle.

## Phase 2: smoke test (about 10 min)

- [ ] Download the checkpoint, load it once, and run one 2s segment of the Auger clip through gate + JSON prompt.
- [ ] Record model load time, peak memory, and per-segment time.
- **Pass:** a valid JSON answer and a gate probability come back.

## Phase 3: parity with Kaggle (about 10 min)

- [ ] Run the batch mode at 2s/150k on all 3 clips (same cell; `RUN_SWEEP = True`, `CONFIGS = [(2, 150000)]`).
- [ ] Compare `hazard_present` per segment against `data/results/kaggle-t4x2/mage_vl_streaming.json`.
- **Pass:** same verdicts on 15/15 segments, or the differences are listed. Greedy decoding on different GPUs can differ slightly, so a mismatch is a finding, not automatically a failure. This checks that the port is right before any speed numbers are trusted.

## Phase 4: live runs (the headline numbers)

Run the live mode (section 6 of the cell) at each power mode, with `power_log.sh` running:

| Run | Power mode | Window | Resolution |
|---|---|---|---|
| L1 | 50W | 2s | 150k |
| L2 | 50W | 4s | 150k |
| L3 | 50W | best window | 300k (doesn't fit a T4; fits the Orin) |
| L4 | MAXN | same 3 configs | |

For each run, record per clip:
- hazard onset
- first correct alert (stream time)
- detection delay
- windows correct / processed
- false alerts

Also record, from `power.log`:
- GPU and total power
- tj max
- over-current count before and after the run

- **Pass for deployment:** detection delay ≤ 5 s on all 3 clips, with 0 over-current events.

## Phase 5: endurance (30 min, unattended)

A camera runs continuously, so a 10s clip doesn't prove stability.

- [ ] Loop the 3 clips back-to-back as one long stream for 30 min in live mode, at the best config from Phase 4.
- **Pass:** no out-of-memory errors, RAM flat over time (no leak), tj stable, gpu_hz stays at max (no thermal throttling), and over-current count unchanged.

## Code changes needed before going to the Orin

1. The cell has Kaggle paths (`/kaggle/input`, `/kaggle/working`) and `range(2)` for two GPUs. The Orin needs a base-dir setting and 1 GPU.
2. `power_log.sh` needs a tag for Mage runs. For example, read the tag from a file the cell writes, so the samples line up with each run instead of all reading `idle`.
3. If decord fails to install: swap its single use (clip length) to cv2.
4. Phase 5 needs a looped-stream input (concatenate the clips with ffmpeg once).

## Order and time

| Phase | Time |
|---|---|
| 0 → 1 → 2 | about 1–1.5 h, mostly the mamba_ssm build |
| 3 + 4 | about 1 h |
| 5 | 30 min, unattended |

If Phase 1 stalls on a package for more than 30 min, stop and report which one; don't keep patching on the device.

# Jetson AGX Orin: deployment notes, quirks and first results

What it took to run the benchmark on the lab's Jetson AGX Orin, what broke,
and what the first runs show. Written 2026-10-09 from the first session on the
board; the last section lists exactly what was left on it.

## The board

| | |
|---|---|
| Module | Jetson AGX Orin 64GB (`/proc/device-tree/model`) |
| Software | L4T R36.4.4 = JetPack 6.2.1, CUDA 12.6, Python 3.10.12 |
| Memory | 61 GiB shared CPU/GPU |
| Disk | 57 GB eMMC; ~25 GB free before setup, ~12 GB after |
| Network | Wi-Fi only. The carrier board's Ethernet uses industrial gold contacts, not RJ45 |
| Account | One shared `nvidia` login, used by other people too |
| Not installed | ffmpeg, tmux/screen, ollama (Docker is installed, but the `nvidia` user wasn't in the `docker` group) |
| Power modes | 15 W, 30 W (default at boot), 50 W, MAXN (`/etc/nvpmodel.conf`) |

Everything for this benchmark lives in `~/LeHoangNamKhanh/VLM-Bench` on the
board and needs no `sudo`: a Python venv, ollama's Jetson build, the ollama
models and the Hugging Face cache all sit inside that folder.

## Quirks, and what to do about each

### 1. The clock resets to 1970 on every boot
The board has no working RTC backup battery (`RTC time: 1970-02-20` after a
reboot), and its time sync is pointed at `1.pool.ntp.org`, which doesn't
resolve on the networks tried. With the clock wrong, **every HTTPS download
fails** (`x509: certificate ... is not yet valid`): pip, ollama pulls,
Hugging Face, GitHub.

- `ntp.ubuntu.com` does answer. Permanent fix (needs `sudo`, run once):
  ```bash
  sudo mkdir -p /etc/systemd/timesyncd.conf.d
  printf '[Time]\nNTP=ntp.ubuntu.com time.cloudflare.com\n' | sudo tee /etc/systemd/timesyncd.conf.d/ntp-servers.conf
  sudo systemctl restart systemd-timesyncd
  timedatectl   # want: System clock synchronized: yes
  ```
- Quick fix when NTP is blocked (the campus Wi-Fi appeared to block it): plain HTTP
  still works, so take the time from a web server's `Date` header:
  ```bash
  sudo date -s "$(curl -sI http://google.com | grep -i '^date:' | cut -d' ' -f2-)"
  ```
- A benchmark run itself doesn't need the right time once the models are
  downloaded: call timings are differences, and `run_orin_suite.sh` only pulls
  models that are missing.

### 2. Wi-Fi is weak and the IP changes
On the campus Wi-Fi the board sat at -79 dBm (link quality 31/70): downloads fell from
8 MB/s to ~100 KB/s and SSH dropped. A phone hotspot gave -51 dBm and 7+ MB/s.
The IP changes with the network (10.0.0.11 on campus Wi-Fi, 10.0.0.12 on the
hotspot), so check `ip -br addr show wlan0` after moving it. Download models on
a good connection; runs are offline after that.

### 3. Docker looked missing, and the disk is too small for its images
Docker 29.8 and the NVIDIA container toolkit were installed on 2026-10-07,
but `nvidia` wasn't in the `docker` group, so every `docker` command was
refused. `sudo usermod -aG docker nvidia` fixes that. Its storage is empty,
and the images this repo or NVIDIA's guides use need more room than the
board has (see vLLM below), so this deployment runs bare metal
(`scripts/setup_orin.sh`).

### 4. NVIDIA's Jetson torch wheels need a library JetPack doesn't ship
`torch` from `https://pypi.jetson-ai-lab.io/jp6/cu126` (2.10 and 2.11) fails
with `ImportError: libcudss.so.0`. The setup that works, copied from the
already-working `~/cosmos-server-env` on the board:
- `torch==2.10.0`, `torchvision==0.25.0` from that index
- `nvidia-cudss-cu12==0.7.1.6` from PyPI
- its folder on `LD_LIBRARY_PATH` (`scripts/orin_env.sh` sets this)

Result: `torch 2.10.0, cuda available: True, device: Orin`.

**Install cuDSS with `--no-deps`.** Its `cuda-toolkit` dependency installs
pip `nvidia-cublas-cu12` 12.9, which torch loads instead of JetPack's
cuBLAS 12.6 and which fails on the first matmul
(`CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)`).
`is_available()` still says True, so check a real matmul.

### 5. Ollama without sudo
Ollama's installer needs `sudo` and installs a board-wide service. Instead,
`setup_orin.sh` unpacks the release archives into `./ollama`:
`ollama-linux-arm64.tar.zst` plus `ollama-linux-arm64-jetpack6.tar.zst`
(v0.40.2). It uses Python's `zstandard` to unpack, in case `zstd` is missing.
`orin_env.sh` runs it on **port 11435**, with models in `./ollama/models`, so
it can't clash with anyone else's ollama on 11434. Its log confirms it found
the GPU:
```
inference compute ... library=CUDA compute=8.7 description=Orin libdirs=ollama,cuda_jetpack6
load_tensors: offloaded 33/33 layers to GPU
```
Harmless warnings: `failed to hydrate cloud model show cache` (ollama trying
to reach its online catalogue) and `could not connect to a running Ollama
instance` from `ollama --version` when the server isn't up.

### 6. No ffmpeg
`setup_orin.sh` installs `imageio-ffmpeg` (a static ffmpeg 7.0.2) into the venv
and links it as `.venv/bin/ffmpeg`.

### 7. Power modes cap clocks; they don't measure watts
The mode names are design budgets, enforced with fixed clock and core limits
(from `/etc/nvpmodel.conf`):

| Mode | GPU max clock | GPU TPCs on | Note |
|---|---|---|---|
| 15 W | 408 MHz | 3 of 8 | |
| 30 W | 612 MHz | 4 of 8 | **default at boot**; the first run was accidentally in this mode |
| 50 W | 816 MHz | 8 of 8 | |
| MAXN | uncapped (1.3 GHz) | 8 of 8 | **no power budget at all** |

`nvpmodel -m <id>` persists across reboots; `jetson_clocks` (locks clocks at
the mode's max) does not, so rerun it after a reboot. Check with `nvpmodel -q`.
Changing modes affects everyone on the board.

### 8. MAXN trips the over-current protection
In MAXN the hardware over-current throttle fired **37 times** during the two
Qwen runs (`/sys/class/hwmon/hwmon6/oc3_event_cnt`, with `oc3_throt_en = 1`;
the desktop shows "System throttled due to over-current"). This is a hardware
clock cut that the devfreq GPU clock reading does **not** show, and the spikes
are shorter than tegrastats' 500 ms samples, so the power log never shows more
than ~46 W. In 50 W mode the same counter stayed at **0** for a whole run.
`power_log.sh` now records the counter on every sample, and `summary.py`
reports the number of events per model (`oc` column).

### 9. Thermals
This carrier board's first passive (throttling) trip point is **70 °C**
(cpu/gpu zones), lower than NVIDIA's dev kit; 99 °C is heavy throttling and
104 °C shutdown. The fan already ran at 100% (`pwm1 = 255`). Observed maxima:
64 °C in MAXN, 58 °C in 50 W, so no thermal throttling. Temperature climbs
over a run (55 → 62 °C over 18 min for qwen3.5:4b) and carries over into the
next model (qwen3.5:2b started at 62 °C), so let the board cool to ~55 °C
between modes for comparable starts.

### 10. Smaller gotchas
- `pkill -f <pattern>` over SSH can kill the SSH command itself when the
  pattern appears in it; use `pkill -f "[r]un_orin_suite.sh"`.
- Don't overwrite a bash script while it's running: bash reads scripts as it
  goes, so the run can break.
- The `!` prefix in Claude Code has no terminal, so `sudo` password prompts
  fail there; run `sudo` in a real terminal on the board.
- Paste commands one line at a time; two lines merged into one gave
  `cd: too many arguments`.

## How to run it

One-time setup on the board (downloads ~2.5 GB, then ~8 GB of models):
```bash
cd ~/LeHoangNamKhanh/VLM-Bench
scripts/setup_orin.sh            # venv + CUDA torch + ollama + ffmpeg; must print "CUDA ok"
source scripts/orin_env.sh
ollama serve &                   # only for pulling
ollama pull qwen3.5:4b
ollama pull qwen3.5:2b
ollama pull hf.co/apolo13x/Cosmos-Reason2-2B-GGUF:Q4_K_M
kill %1
```

Each run:
```bash
sudo nvpmodel -m 3 && sudo jetson_clocks   # pick the mode first: 0 = MAXN, 3 = 50 W
scripts/run_orin_suite.sh                  # all three ollama models
scripts/run_orin_suite.sh orin-cosmos-reason2-2b   # or just the named ones
scripts/run_orin_suite.sh --cosmos-edge    # also Cosmos 3 Edge (needs the HF login first)
```
The suite restarts ollama before each model, skips downloads for models that
are already there, and writes to `data/results/orin/`:

| File | Contents |
|---|---|
| `orin-<model>.json` | one record per call: response, wall time, prompt/generation tokens and times |
| `power.log` | every 500 ms: model tag, GPU clock, over-current count, tegrastats line |
| `power.log.info` | power mode and GPU max clock at the start of each run |
| `ollama_ps.log` | `ollama ps` after each model; must say `100% GPU` |
| `suite.log` | console output |

The run takes ~15–20 min per model at window size 5 (96 calls). Move
`data/results/orin` aside before switching power mode, or the next run's files
will mix with it.

Watching it from the board:
```bash
cd ~/LeHoangNamKhanh/VLM-Bench/data/results/orin
tail -f suite.log
tail -f power.log
cat ollama_ps.log
tegrastats
```

Summaries and figures, on any machine with the results copied over:
```bash
scp -r nvidia@<orin-ip>:LeHoangNamKhanh/VLM-Bench/data/results/orin data/results/orin-50w
python3 -m vlm_bench.summary data/results/rtx3070 data/results/orin-maxn data/results/orin-50w
python3 -m vlm_bench.scoring --labels labels/clips.csv data/results/orin-50w/*.json
python3 scripts/plot_power_figure.py data/results/orin-50w     # needs matplotlib
```

## First results (window size 5, fps 2, stride 1)

Data: `data/results/orin-maxn/`, `data/results/orin-50w/`, combined table in
`data/results/summary.csv`. Figures: `figures/orin-maxn_*.png`,
`figures/orin-50w_*.png`.

| Board / mode | Model | s per call (json / open) | gen tok/s | avg W | peak W* | J per call | max °C | over-current events |
|---|---|---|---|---|---|---|---|---|
| Orin MAXN | qwen3.5:4b | 11.0 / 15.3 | 32.1 | 40.2 | 45.5 | 529 | 61.9 | 37 across both Qwen runs |
| Orin MAXN | qwen3.5:2b | 6.8 / 9.2 | 48.5 | 38.0 | 43.9 | 304 | 64.0 | (see above) |
| Orin 50 W | Cosmos-Reason2-2B Q4_K_M | 12.6 / 10.2 | 46.1 | 22.2 | 29.5 | 253 | 57.8 | **0** |
| RTX 3070 (window 3) | qwen3.5:4b | 3.2 / 5.3 | 84.6 | – | – | – | – | – |
| RTX 3070 (window 3) | qwen3.5:2b | 2.3 / 3.5 | 108.3 | – | – | – | – | – |
| RTX 3070 (window 3) | Cosmos-Reason2-2B Q4_K_M | 2.6 / 2.5 | 175.1 | – | – | – | – | – |

\* Highest 500 ms sample. Module power = VDD_GPU_SOC + VDD_CPU_CV + VIN_SYS_5V0,
so it excludes the carrier board, fan and Wi-Fi; energy per call = mean
module power × mean call time. Every call succeeded (96/96 per model), and
every ollama model ran 100% on the GPU.

**Not yet comparable across rows:** the Qwen models ran in MAXN and Cosmos
Reason 2 in 50 W, and the RTX 3070 rows are window size 3. The RTX 3070's
window-5 results exist in another session and haven't been pushed yet.

### Accuracy at window size 5 is not measuring anything yet
At window size 5 only **6 of 48** windows are hazard-free under the labels in
`labels/clips.csv`, and **no model ever answered "no hazard"**:

| Model | said yes | said no | unparsed |
|---|---|---|---|
| qwen3.5:4b (MAXN) | 48 | 0 | 0 |
| qwen3.5:2b (MAXN) | 48 | 0 | 0 |
| Cosmos-Reason2-2B (50 W) | 45 | 0 | 3 (hit the 512-token cap) |

So the accuracy/F1 in the summary (0.88/0.93, 0.91/0.95) is the share of
hazard windows, the score of a model that always says yes. Report these as
"never gave the all-clear", not as accuracy. A real measurement needs clips
with more hazard-free footage, or balanced accuracy (scoring safe and
hazardous windows separately).

### Why the Orin is ~3x slower than the RTX 3070
Per qwen3.5:4b call (Orin MAXN, window 5, vs RTX 3070, window 3):
- **Prompt** (5 images, ~4,900 tokens vs ~3,000): ~700 tok/s on the Orin vs
  ~2,080 tok/s on the RTX. Prefill is compute-bound: a ~40 W module against a
  ~220 W desktop GPU. This is ~65–75% of each Orin call.
- **Generation**: 32 vs 85 tok/s. Decoding is memory-bandwidth-bound: 204.8 GB/s
  (Orin) vs 448 GB/s (RTX 3070), a 2.2x gap.
- Window size 5 sends 63% more prompt tokens than window size 3, so part of
  the gap is the setting, not the hardware.

In energy, the Orin looks better: the RTX 3070 alone is rated around 220 W.

### MAXN vs 50 W
- MAXN had no power budget: ~40 W average and short current spikes that
  tripped the over-current protection 37 times, so its timings include
  hardware throttling we can't place in time.
- 50 W stayed far under its budget (29.5 W peak sample, 22 W average) with zero
  over-current events. For Cosmos Reason 2's open-prompt calls, 50 W took
  10.2 s at 22.2 W (~226 J) against MAXN's 7.1 s at 34.0 W (~240 J, from the
  15-call partial run in `data/results/orin-maxn/partial/`): about 45% slower
  for about 6% less energy. A full MAXN run is needed to confirm it.
- In 50 W the GPU clock wasn't locked (`jetson_clocks` wasn't rerun after the
  mode change): 90% of samples were at the 816 MHz cap, the rest lower between
  calls. Rerun `jetson_clocks` after `nvpmodel` for steady clocks.

## Smaller frames (480p, 360p)

Prompt reading is ~75% of each Orin call, and its cost scales with the number
of image tokens, which scales with pixels (Qwen-VL-family encoders use about
one token per 32x32 px). `benchmark.frame_height` (or `--frame-height`)
scales frames before sending, keeping the aspect ratio, with a separate
frame cache per height:

| Config suffix | Frame size | Tokens per frame vs 720p |
|---|---|---|
| (none) | 1280x720 | 100% |
| `-480p` | 854x480 | ~44% |
| `-360p` | 640x360 | ~25% |

```bash
scripts/run_orin_suite.sh orin-cosmos-reason2-2b orin-cosmos-reason2-2b-480p orin-cosmos-reason2-2b-360p
```
Each record stores `frame_height`, and the summary's `res` column shows it.
Until the labels have more hazard-free windows, this measures speed only:
accuracy can't drop when every model already answers "yes" everywhere.

## Feeding the window as a video

Cosmos-Reason2-2B is a Qwen3-VL model, and its video processor encodes
**consecutive frames in pairs** (`temporal_patch_size = 2`): a 5-frame window
sent as one video (padded to 6 frames) costs 3 token grids, where 5 separate
images cost 5. Counted with the real Qwen3-VL processor (transformers 5.19):

| 5-frame window | as 5 images | as 1 video | saving |
|---|---|---|---|
| 720p | 4,400 vision tokens | 2,640 | -40% |
| 480p | 2,025 | 1,215 | -40% |
| 360p | 1,100 | 660 | -40% |

480p video is 72% fewer tokens than the 720p images the first runs sent. This
matches the intended design (a YOLO trigger, then the frames after it go to
the VLM as one clip), and it's the input the model was trained on.

Two defaults would have spoiled the comparison, so both video paths override
them: the processor's pixel budget (~786k pixels for the whole clip, which
would quietly shrink 5 frames at 720p to ~512x288) and its frame resampling.
Frames keep their resolution (set only by `frame_height`), every frame is
used, and the real 2 fps is passed so the frame-pair timestamps are right
(without it the processor assumes 24 fps).

Ollama can't take video, so video runs need one of:
- **transformers** (`run-hf`, `vlm_bench/hf_vlm_backend.py`): configs
  `orin-hf-cosmos-reason2-2b-images` / `-video`, run with
  `scripts/run_orin_suite.sh orin-hf-cosmos-reason2-2b-images orin-hf-cosmos-reason2-2b-video`.
  Records `vision_tokens` and time to first token.
- **vLLM** (`run-vllm`): `config/orin-vllm-cosmos-reason2-2b.yaml` runs the
  same windows as images, then as video. Each window is sent as a lossless
  clip (libx264 `-qp 0`, or FFV1 when ffmpeg lacks x264), checked
  pixel-identical to the source frames.

Both use `nvidia/Cosmos-Reason2-2B` (BF16, 4.9 GB, gated: accept its
licence on huggingface.co and log in once). **No image-vs-video results exist
yet**: the vLLM attempt stopped on a bug (below), and the transformers path
hasn't been run on the board. The ollama GGUF of Cosmos Reason 2 and the BF16
download were both removed from the board (2026-10-09); the token counts above
come from the processor, which needs no model weights.

## vLLM: attempted, shelved (2026-10-09)

vLLM was set up without Docker and got as far as a running server, then
crashed on the first real request with a bug in vllm 0.20.0's Qwen3-VL code.
The attempt was stopped there and removed from the board; logs and the
environment snapshot are in `data/results/orin-vllm-attempt/`. Everything
below is what it took, so the next attempt starts from the end.

**Why no Docker:** Docker 29.8 is installed (since 2026-10-07; the `nvidia`
user is now in the `docker` group), but NVIDIA's Orin image
`ghcr.io/nvidia-ai-iot/vllm:latest-jetson-orin` is 9.1 GB compressed, ~20 GB
unpacked, and didn't fit the eMMC. Instead: NVIDIA's Jetson index
(`https://pypi.jetson-ai-lab.io/jp6/cu126`) has vLLM wheels for JetPack 6 /
Python 3.10 (0.16, 0.19, 0.20; the 0.20.0 wheel is 491 MB), installed into
its own venv by `scripts/setup_orin_vllm.sh` (5.2-5.9 GB installed).

**Problems hit, in order, and their fixes (all in the scripts now):**

| # | Symptom | Cause | Fix |
|---|---|---|---|
| 1 | `import vllm._C`: `undefined symbol: _ZN3c1013MessageLoggerC1ENS_14SourceLocationEib` | the wheel is built against torch **2.11**, not 2.10 | torch 2.11.0 + torchvision 0.26.0 from the Jetson index |
| 2 | `ModuleNotFoundError: No module named 'xgrammar'` at server start | the wheel doesn't declare xgrammar | xgrammar **0.2.5.post1**: newer ones (0.2.8) need apache-tvm-ffi >= 0.1.11, but vLLM pins **0.1.9** (FlashInfer uses it) |
| 3 | `CUBLAS_STATUS_ALLOC_FAILED when calling cublasCreate(handle)` on the first matmul, **in both venvs** | `nvidia-cudss-cu12` depends on `cuda-toolkit`, which installs pip **`nvidia-cublas-cu12` 12.9.2.10** (a desktop/server build); torch loads it before JetPack's cuBLAS 12.6.1.4, and it can't initialise on the Orin (driver 540.4.0 = CUDA 12.6) | uninstall `nvidia-cublas-cu12`; install cuDSS with `--no-deps`; setup now checks a real bf16 matmul, not just `torch.cuda.is_available()` |
| 4 | `No module named 'triton'` during engine start (torch.compile, inductor backend) | the wheel doesn't declare Triton | Triton **3.6.0** from the Jetson index |
| 5 | Triton: `fatal error: cuda.h: No such file or directory` | the Jetson Triton wheel ships no CUDA headers | `CPATH=/usr/local/cuda/include` and `TRITON_PTXAS_PATH=/usr/local/cuda/bin/ptxas` (in `serve_vllm.sh`); test: `torch.compile on GPU ok: True` |
| 6 | **Server crashes on the first real request**: `ValueError: Requested more deepstack tokens than available in buffer: num_tokens=336 > self.deepstack_input_embeds_num_tokens=323` (in `qwen3_vl.py` `_get_deepstack_input_embeds`, under CUDA-graph replay) | a vllm 0.20.0 bug in Qwen3-VL's deepstack buffer; the 5-blank-image warm-up call succeeded (HTTP 200), the first 5 x 720p images call killed the engine | **not fixed.** Disabling prefix caching didn't help (same error). Untried next steps: `--enforce-eager` (no CUDA graphs), `--no-enable-chunked-prefill` or a larger `--max-num-batched-tokens`, or vllm 0.19.0 from the same index |

**What did work, for reference:**
- `vllm 0.20.0+cu126`, torch 2.11.0, Triton 3.6.0, xgrammar 0.2.5.post1,
  apache-tvm-ffi 0.1.9, flashinfer 0.6.8 on the Orin GPU.
- Server start (50 W mode, `nvidia/Cosmos-Reason2-2B` BF16,
  `--max-model-len 8192 --gpu-memory-utilization 0.5`): model loads in ~5 s
  using 4.24 GiB; torch.compile 70.9 s cold / 30.4 s with its cache;
  26.4 GiB left for the KV cache (247k-261k tokens); CUDA graph capture
  12 s, 0.64 GiB; total engine init 121 s cold / 76 s warm.
- The benchmark side (`run-vllm`, images and video, lossless clips,
  `scripts/run_orin_vllm.sh` with power logging) was tested only against a
  stand-in server: no real vLLM results exist.

## Cosmos 3 Edge

- **The weights are already on the board** in `~/models/Cosmos3-Edge`
  (downloaded 2026-10-07 with `~/cosmos-server-env`, a FastAPI setup for the
  same model). `config/orin-cosmos-edge.yaml` points there, so it runs with
  no Hugging Face login and no download. Treat that folder as read-only.
- **It only loads the reasoner**: the vision encoder + 28-layer, 2048-wide
  text model (4.87 GB in BF16). The VAE and diffusion parts aren't loaded.
- **Video doesn't save tokens on it**: its video processor has
  `temporal_patch_size: 1`, so each frame costs its full grid either way.
- **Why ~44 tok/s**: decoding reads every weight once per token, and the
  Orin's 204.8 GB/s over ~4.9 GB of BF16 weights caps it near 40-50 tok/s.
  The only real speed-up is smaller weights (FP8 or 4-bit), which this new
  architecture may not support in vLLM or llama.cpp yet.
- **Output length matters more**: on the RTX 3070 it averaged 666 generated
  tokens per call (its reasoning), which is ~15 s at 44 tok/s before any
  prompt reading. A shorter answer is the biggest latency lever.

## Environment snapshots

Every run now writes `<results>.env.md` next to its JSON
(`scripts/snapshot_env.sh`): board model, L4T/kernel, power mode, GPU and CPU
clocks and governors, fan, over-current counters, temperatures, memory, driver
and CUDA/cuBLAS versions, every relevant package in both venvs, ffmpeg,
ollama version and models, Hugging Face model revisions, the vLLM server's
command and startup figures, other heavy processes, Wi-Fi link, git commit,
sha256 of every script/module/label file, the full config and each video's
hash/size/fps. Compare these files line by line against the home setup
before comparing any numbers. Example: `data/results/orin-vllm-attempt/orin-vllm-cosmos-reason2-2b.env.md`.

Things that differed between the runs so far and are easy to miss:
- **Power mode and clock locking.** MAXN runs had `jetson_clocks` (GPU locked
  at 1.3 GHz); the 50 W run didn't (GPU between 306 and 816 MHz, 90% of
  samples at 816). `jetson_clocks` is lost on every reboot, `nvpmodel` isn't.
- **Over-current counters reset on reboot.** The 37 MAXN events were since
  the 01:05 boot; after the later reboot the counter read 0,0,0.
- **Starting temperature.** qwen3.5:4b started at 55 C, qwen3.5:2b at 62 C
  (straight after the 4B), Cosmos Reason 2 at 55 C after a cool-down.
- **Frame source.** All runs used the same three 10 s, 1280x720 clips,
  extracted at 2 fps with ffmpeg 7.0.2 (static, from imageio-ffmpeg on the
  board); a different ffmpeg can produce slightly different PNGs.
- **Prompt cache.** ollama keeps a model loaded for 10 min between calls and
  reuses the KV cache for an identical prefix; the suite restarts ollama per
  model, so the first call of each model is never cached, later ones may be.
- **Network** only matters for downloads; runs are offline.
- **Model builds.** Cosmos Reason 2 ran as the community Q4_K_M GGUF
  (`hf.co/apolo13x/Cosmos-Reason2-2B-GGUF:Q4_K_M`), not NVIDIA's BF16/FP8.

## State of the board when this session ended (2026-10-09)

Left in place (all inside `~/LeHoangNamKhanh/VLM-Bench` unless noted):
- the code, configs and results; `.venv` (torch 2.10.0, CUDA + cuBLAS
  verified); ollama v0.40.2 (Jetson build only) with `qwen3.5:4b` and
  `qwen3.5:2b`. Nothing runs in the background and nothing starts at boot.
- `/etc/systemd/timesyncd.conf.d/ntp-servers.conf` (NTP via ntp.ubuntu.com
  and time.cloudflare.com), so the clock can fix itself where NTP isn't
  blocked. Harmless for other users.
- the `nvidia` user's membership of the `docker` group (it already has sudo).
- this PC's SSH public key in `~/.ssh/authorized_keys` (remove that line to
  revoke it).
- **power mode MODE_50W.** The board boots in MODE_30W by default; set it
  back for other users with `sudo nvpmodel -m 2`.

Removed from the board:
- the Hugging Face token (`.hf/token`, `.hf/stored_tokens`): it was readable
  by anyone using the shared account.
- `.venv-vllm` (5.2 GB), the Cosmos-Reason2-2B BF16 weights (4.9 GB), vLLM's
  compile/kernel caches and its temp sockets and lock files in `/tmp`.
- ollama's desktop-GPU CUDA builds (`cuda_v12`, `cuda_v13`, 2.1 GB), the
  pip download cache (1.6 GB, shared account), the ollama Cosmos Reason 2
  GGUF (2.1 GB) and the stray processes from the first power logger.
- the pip-installed cuBLAS 12.9 in `.venv` (see vLLM problem 3).

Disk after cleanup: 18 GB free of 57 GB. Not touched: `~/models`
(Cosmos 3 Edge weights), `~/cosmos-server-env`, `~/hf-download-env` and the
2026-10-07 caches in `~/.cache`, which belong to whoever set them up.

## Open items
1. Run both Qwen models in 50 W so every model has the same mode
   (`scripts/run_orin_suite.sh orin-qwen35-4b orin-qwen35-2b`), and Cosmos
   Reason 2 in MAXN with the over-current counter logged.
2. Fix the clock permanently (quirk 1), or ask the owner for an RTC battery.
3. Decide the latency and power budgets for the deployment; they decide
   which mode the headline numbers should use.
4. Accuracy: more hazard-free footage, or balanced accuracy in the scorer.
5. Merge in the RTX 3070 window-5 results from the other session.
6. Cosmos Reason 2 as images vs video: try `run-hf` (transformers) first,
   which avoids vLLM's deepstack bug; or vLLM with `--enforce-eager`.
7. Cosmos 3 Edge on the Orin, from the weights already in `~/models`.

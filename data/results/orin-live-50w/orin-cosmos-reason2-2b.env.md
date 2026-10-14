# Environment snapshot
taken: 2026-10-14T12:57:06+10:00   clock synced: no
uptime: up 6 minutes   load: 0.11 0.48 0.33

## Hardware
model: NVIDIA Jetson AGX Orin 64GB
# R36 (release), REVISION: 4.4, GCID: 41062509, BOARD: generic, EABI: aarch64, DATE: Mon Jun 16 16:07:13 UTC 2025
kernel: 5.15.148-tegra
cpu cores: 12   ram: 61Gi
disk free: 18G of 57G

## Power and clocks
NV Power Mode: MODE_50W
3
gpu: cur 306000000 min 306000000 max 816000000 governor nvhost_podgov
cpu0:806400/1497600/schedutil cpu1:729600/1497600/schedutil cpu10:729600/1497600/schedutil cpu11:1420800/1497600/schedutil cpu2:729600/1497600/schedutil cpu3:729600/1497600/schedutil cpu4:1497600/1497600/schedutil cpu5:729600/1497600/schedutil cpu6:729600/1497600/schedutil cpu7:1420800/1497600/schedutil cpu8:1420800/1497600/schedutil cpu9:1420800/1497600/schedutil   (cpu: cur/max kHz/governor)
emc (memory) clock: (unreadable: /sys/kernel/debug/bpmp/debug/clk/emc/rate)
fan pwm (0-255): 161
over-current events (oc1,oc2,oc3): 0,0,0
jetson_clocks: clocks are locked only if gpu cur == max above while idle

## Thermals (C)
cpu-thermal=44 gpu-thermal=38 soc0-thermal=41 soc1-thermal=41 soc2-thermal=40 tj-thermal=44 iwlwifi_1=33 

## Memory
               total        used        free      shared  buff/cache   available
Mem:           62841        2215       58932          29        1693       59940
Swap:          31420           0       31420
tegrastats sample: 10-14-2026 12:57:07 RAM 2413/62842MB (lfb 5x4MB) SWAP 0/31421MB (cached 0MB) CPU [3%@729,7%@729,1%@729,1%@729,2%@729,5%@729,0%@729,0%@729,0%@729,0%@729,0%@729,0%@729] GR3D_FREQ 0% cpu@43.781C iwlwifi_1@33C soc2@40.125C soc0@40.968C gpu@39C tj@44.093C soc1@41.75C VDD_GPU_SOC 2417mW/2417mW VDD_CPU_CV 241mW/241mW VIN_SYS_5V0 4692mW/4692mW

## Driver and CUDA
| NVIDIA-SMI 540.4.0                Driver Version: 540.4.0      CUDA Version: 12.6     |
libcublas.so.12.6.1.4 libcudart.so.12.6.68 
nvcc: Build cuda_12.6.r12.6/compiler.34714021_0

## Python environments
### .venv (Python 3.10.12)
accelerate             1.15.0
huggingface_hub        1.33.0
imageio-ffmpeg         0.6.0
numpy                  2.2.6
nvidia-cuda-nvrtc-cu12 12.9.86
nvidia-cudss-cu12      0.7.1.6
pillow                 12.3.0
safetensors            0.8.0
tokenizers             0.23.2
torch                  2.10.0
torchvision            0.25.0
transformers           5.19.0
ffmpeg: ffmpeg version 7.0.2-static https://johnvansickle.com/ffmpeg/  Copyright (c) 2000-2024 the FFmpeg developers

## Ollama
Warning: client version is 0.40.2   host: 127.0.0.1:11435   cuda builds: cuda_jetpack6 

## Models on disk (Hugging Face cache revisions)

## vLLM server
not running

## Other GPU / heavy processes
    PID USER     %CPU %MEM     ELAPSED COMMAND
   2099 nvidia    4.1  0.4       06:22 gnome-shell
   2209 root      3.0  0.1       06:20 packagekitd
   1348 root      0.2  0.1       06:26 dockerd
   2314 nvidia    1.4  0.1       06:19 gnome-software
   3724 root      3.3  0.1       04:54 python3
   2317 nvidia    0.0  0.1       06:19 evolution-alarm
   1624 root      2.7  0.1       06:25 Xorg

## Network
wifi: ESSID:"campus-wifi" Bit Rate=131.6 Mb/s Signal level=-82 dBm   ip: 10.0.0.10/18

## Code and config
git: no .git (copied tree)
2dca6f4a9afa vlm_bench/answers.py
830d0e711e8c vlm_bench/cli.py
047ab6981eff vlm_bench/colab_glue.py
d410841bc483 vlm_bench/config.py
00cbdb08c950 vlm_bench/cosmos_backend.py
54f5d44a5269 vlm_bench/environment.py
505b6af01c53 vlm_bench/frames.py
314c0af374bf vlm_bench/hf_vlm_backend.py
471ae41c7812 vlm_bench/__init__.py
a9b7e244ef0b vlm_bench/live.py
b113b1ff36a7 vlm_bench/ollama_backend.py
9f62313aba98 vlm_bench/prompts.py
7e68d212b076 vlm_bench/report.py
6c6972d081bf vlm_bench/runner.py
0bead9229678 vlm_bench/scoring.py
3a6581218512 vlm_bench/summary.py
acb9bf9c0265 vlm_bench/vllm_backend.py
a9847c9a3c1e scripts/bootstrap-orin.sh
c6371a95d639 scripts/orin_env.sh
09f5ec6e464a scripts/power_log.sh
58d437857eae scripts/run_orin_live_usb.sh
07ca2c821338 scripts/run_orin_suite.sh
bd44d87d8608 scripts/run_orin_vllm.sh
330aa580d105 scripts/run_test_suite.sh
e4d770f452c9 scripts/serve_vllm.sh
8b94263c033c scripts/setup_orin.sh
f897611be96e scripts/setup_orin_vllm.sh
a536a27700cb scripts/snapshot_env.sh
47c367609782 labels/clips.csv
### config/orin-cosmos-reason2-2b.yaml
platform: orin
paths:
  root: "./data"
  results_dir: "./data/results/orin"
  ollama_models_dir: "./ollama/models"
ollama:
  url: "http://127.0.0.1:11435"
  log_path: "./data/results/orin/ollama_serve.log"
  models:
    - name: "hf.co/apolo13x/Cosmos-Reason2-2B-GGUF:Q4_K_M"
      max_tokens: 512
      num_ctx: 8192
cosmos_edge:
  enabled: false
benchmark:
  fps: 2
  window_size: 5
  stride: 1
videos:
  933f0696df5b  data/videos/Auger_to_Worker_Collision.mp4
  ee54e9131843  data/videos/Crushing_Between_Truck_and_Infrastructure.mp4
  8f9a0f4a46a3  data/videos/Edge_and_Rollover_Hazard__.mp4

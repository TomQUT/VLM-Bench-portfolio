# Environment snapshot
taken: 2026-10-14T13:03:58+10:00   clock synced: no
uptime: up 13 minutes   load: 1.41 0.88 0.54

## Hardware
model: NVIDIA Jetson AGX Orin 64GB
# R36 (release), REVISION: 4.4, GCID: 41062509, BOARD: generic, EABI: aarch64, DATE: Mon Jun 16 16:07:13 UTC 2025
kernel: 5.15.148-tegra
cpu cores: 12   ram: 61Gi
disk free: 16G of 57G

## Power and clocks
NV Power Mode: MODE_50W
3
gpu: cur 714000000 min 306000000 max 816000000 governor nvhost_podgov
cpu0:1420800/1497600/schedutil cpu1:1420800/1497600/schedutil cpu10:729600/1497600/schedutil cpu11:1420800/1497600/schedutil cpu2:1420800/1497600/schedutil cpu3:1420800/1497600/schedutil cpu4:729600/1497600/schedutil cpu5:1420800/1497600/schedutil cpu6:1420800/1497600/schedutil cpu7:1420800/1497600/schedutil cpu8:729600/1497600/schedutil cpu9:729600/1497600/schedutil   (cpu: cur/max kHz/governor)
emc (memory) clock: (unreadable: /sys/kernel/debug/bpmp/debug/clk/emc/rate)
fan pwm (0-255): 255
over-current events (oc1,oc2,oc3): 0,0,0
jetson_clocks: clocks are locked only if gpu cur == max above while idle

## Thermals (C)
cpu-thermal=47 gpu-thermal=41 soc0-thermal=43 soc1-thermal=44 soc2-thermal=42 tj-thermal=46 iwlwifi_1=34 

## Memory
               total        used        free      shared  buff/cache   available
Mem:           62841       11148       47492          29        4200       50999
Swap:          31420           0       31420
tegrastats sample: 10-14-2026 13:04:00 RAM 11406/62842MB (lfb 7x4MB) SWAP 0/31421MB (cached 0MB) CPU [6%@729,8%@729,3%@729,2%@729,1%@729,3%@729,0%@729,0%@729,4%@729,2%@729,0%@729,0%@729] GR3D_FREQ 0% cpu@46.375C iwlwifi_1@34C soc2@42.343C soc0@43.625C gpu@41.312C tj@46.437C soc1@43.937C VDD_GPU_SOC 2659mW/2659mW VDD_CPU_CV 241mW/241mW VIN_SYS_5V0 4492mW/4492mW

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
ollama version is 0.40.2   host: 127.0.0.1:11435   cuda builds: cuda_jetpack6 
NAME                                            ID              SIZE      MODIFIED           
hf.co/apolo13x/Cosmos-Reason2-2B-GGUF:Q4_K_M    5b13749607f2    2.1 GB    About a minute ago    
qwen3.5:4b                                      d8b0f5e9760c    3.3 GB    4 days ago            
qwen3.5:2b                                      0689d44085e0    2.7 GB    4 days ago            

## Models on disk (Hugging Face cache revisions)

## vLLM server
not running

## Other GPU / heavy processes
    PID USER     %CPU %MEM     ELAPSED COMMAND
  14684 nvidia    195  8.2       01:43 llama-server
   2099 nvidia    3.5  0.4       13:14 gnome-shell
   2209 root      1.7  0.1       13:12 packagekitd
  14239 nvidia    3.4  0.1       01:47 ollama
   2314 nvidia    0.7  0.1       13:11 gnome-software
   1348 root      0.1  0.1       13:18 dockerd
   3724 root      2.8  0.1       11:46 python3

## Network
wifi: ESSID:"campus-wifi" Bit Rate=162.5 Mb/s Signal level=-75 dBm   ip: 10.0.0.10/18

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
### config/orin-qwen35-4b.yaml
platform: orin
paths:
  root: "./data"
  results_dir: "./data/results/orin"
  ollama_models_dir: "./ollama/models"
ollama:
  url: "http://127.0.0.1:11435"
  log_path: "./data/results/orin/ollama_serve.log"
  models:
    - name: "qwen3.5:4b"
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

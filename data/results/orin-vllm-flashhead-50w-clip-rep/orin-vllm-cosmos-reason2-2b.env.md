# Environment snapshot
taken: 2026-10-14T15:49:55+10:00   clock synced: no
uptime: up 2 hours, 59 minutes   load: 1.87 1.91 1.75

## Hardware
model: NVIDIA Jetson AGX Orin 64GB
# R36 (release), REVISION: 4.4, GCID: 41062509, BOARD: generic, EABI: aarch64, DATE: Mon Jun 16 16:07:13 UTC 2025
kernel: 5.15.148-tegra
cpu cores: 12   ram: 61Gi
disk free: 16G of 57G

## Power and clocks
NV Power Mode: MODE_50W
3
gpu: cur 306000000 min 306000000 max 816000000 governor nvhost_podgov
cpu0:1344000/1497600/schedutil cpu1:1420800/1497600/schedutil cpu10:729600/1497600/schedutil cpu11:1420800/1497600/schedutil cpu2:1497600/1497600/schedutil cpu3:1497600/1497600/schedutil cpu4:1497600/1497600/schedutil cpu5:1344000/1497600/schedutil cpu6:1420800/1497600/schedutil cpu7:729600/1497600/schedutil cpu8:729600/1497600/schedutil cpu9:1420800/1497600/schedutil   (cpu: cur/max kHz/governor)
emc (memory) clock: (unreadable: /sys/kernel/debug/bpmp/debug/clk/emc/rate)
fan pwm (0-255): 255
over-current events (oc1,oc2,oc3): 0,0,0
jetson_clocks: clocks are locked only if gpu cur == max above while idle

## Thermals (C)
cpu-thermal=50 gpu-thermal=45 soc0-thermal=48 soc1-thermal=48 soc2-thermal=46 tj-thermal=50 iwlwifi_1=41 

## Memory
               total        used        free      shared  buff/cache   available
Mem:           62841       40275        7565          37       14999       21864
Swap:          31420           0       31420
tegrastats sample: 10-14-2026 15:49:56 RAM 40948/62842MB (lfb 61x4MB) SWAP 0/31421MB (cached 0MB) CPU [5%@729,6%@729,5%@729,2%@729,8%@806,3%@806,3%@806,2%@806,10%@729,13%@729,14%@729,22%@729] GR3D_FREQ 0% cpu@50.531C iwlwifi_1@40C soc2@46.687C soc0@48.156C gpu@45.468C tj@50.75C soc1@48.531C VDD_GPU_SOC 2419mW/2419mW VDD_CPU_CV 483mW/483mW VIN_SYS_5V0 4492mW/4492mW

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
### .venv-vllm (Python 3.10.12)
apache-tvm-ffi                           0.1.9
huggingface_hub                          0.36.2
numpy                                    2.2.6
nvidia-cudnn-frontend                    1.14.1
nvidia-cudss-cu12                        0.7.1.6
nvidia-cutlass-dsl                       4.8.0
nvidia-cutlass-dsl-libs-base             4.8.0
nvidia-cutlass-dsl-libs-core             4.8.0
nvidia-cutlass-dsl-libs-cu12             4.8.0
nvidia-ml-py                             13.615.71
pillow                                   12.3.0
safetensors                              0.8.0
tokenizers                               0.22.2
torch                                    2.11.0
torchvision                              0.26.0
transformers                             4.57.6
triton                                   3.6.0
vllm                                     0.20.0+cu126
xgrammar                                 0.2.5.post1
ffmpeg: ffmpeg version 7.0.2-static https://johnvansickle.com/ffmpeg/  Copyright (c) 2000-2024 the FFmpeg developers

## Ollama
Warning: client version is 0.40.2   host: 127.0.0.1:11435   cuda builds: cuda_jetpack6 

## Models on disk (Hugging Face cache revisions)
embedl--Cosmos-Reason2-2B-W4A16-Edge2-FlashHead: revision 9e4e46b4accf298a34d6db02ba637e9ecc175b6c  size 2.7G

## vLLM server
up on :8000, serving: "id":"cosmos-reason2-2b" "root":"embedl/Cosmos-Reason2-2B-W4A16-Edge2-FlashHead" "max_model_len":8192 "id":"modelperm-9d0a75faa38e7045" 
command: /media/nvidia/11c33da7-8b10-4be0-af84-85ca3f0c8dba/vllm/venv/bin/python /home/nvidia/LeHoangNamKhanh/VLM-Bench-orin-live/.venv-vllm/bin/vllm serve embedl/Cosmos-Reason2-2B-W4A16-Edge2-FlashHead --served-model-name cosmos-reason2-2b --host 127.0.0.1 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.5 --limit-mm-per-prompt {"image": 5, "video": 1} --media-io-kwargs {"video": {"num_frames": -1}} --no-enable-prefix-caching --compilation-config {"cudagraph_mode":"FULL_DECODE_ONLY"}

## Other GPU / heavy processes
    PID USER     %CPU %MEM     ELAPSED COMMAND
 165741 nvidia   69.3  6.1       02:21 VLLM::EngineCor
 165440 nvidia   26.8  2.6       03:00 vllm
   2099 nvidia    0.5  0.5    02:59:11 gnome-shell
   2314 nvidia    0.0  0.1    02:59:08 gnome-software
   1348 root      0.0  0.1    02:59:15 dockerd
   2510 nvidia    0.0  0.1    02:59:08 tracker-miner-f
   3724 root      2.4  0.1    02:57:43 python3

## Network
wifi: ESSID:"campus-wifi" Bit Rate=172 Mb/s Signal level=-74 dBm   ip: 10.0.0.10/18

## Code and config
git: no .git (copied tree)
2dca6f4a9afa vlm_bench/answers.py
ca830d11e71e vlm_bench/cli.py
047ab6981eff vlm_bench/colab_glue.py
2f33197f0e1d vlm_bench/config.py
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
5620cd4f6911 vlm_bench/vllm_backend.py
a9847c9a3c1e scripts/bootstrap-orin.sh
c6371a95d639 scripts/orin_env.sh
09f5ec6e464a scripts/power_log.sh
58d437857eae scripts/run_orin_live_usb.sh
07ca2c821338 scripts/run_orin_suite.sh
d28df42b9a8b scripts/run_orin_vllm.sh
330aa580d105 scripts/run_test_suite.sh
774236349ece scripts/serve_vllm.sh
8b94263c033c scripts/setup_orin.sh
c83b58c8a77c scripts/setup_orin_vllm.sh
a536a27700cb scripts/snapshot_env.sh
d9e13d33abb5 scripts/vllm_benchmark.sh
64d5384faaa7 scripts/vllm_compare.sh
3a5d2566296f scripts/vllm_setup.sh
47c367609782 labels/clips.csv
### config/orin-vllm-cosmos-reason2-2b-clip-rep.yaml
platform: orin
paths:
  root: "./data"
  results_dir: "./data/results/orin"
ollama:
  models: []
vllm:
  url: "http://127.0.0.1:8000"
  models:   # names must match the server's --served-model-name
    - name: "cosmos-reason2-2b"
      max_tokens: 512
      input_mode: "clip"
      repetition_penalty: 1.1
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

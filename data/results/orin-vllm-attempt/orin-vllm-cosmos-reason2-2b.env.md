# Environment snapshot
taken: 2026-10-09T17:59:01+10:00   clock synced: no
uptime: up 50 minutes   load: 0.54 0.81 0.84

## Hardware
model: NVIDIA Jetson AGX Orin 64GB
# R36 (release), REVISION: 4.4, GCID: 41062509, BOARD: generic, EABI: aarch64, DATE: Mon Jun 16 16:07:13 UTC 2025
kernel: 5.15.148-tegra
cpu cores: 12   ram: 61Gi
disk free: 7.3G of 57G

## Power and clocks
NV Power Mode: MODE_50W
3
gpu: cur 306000000 min 306000000 max 816000000 governor nvhost_podgov
cpu0:1267200/1497600/schedutil cpu1:729600/1497600/schedutil cpu10:1420800/1497600/schedutil cpu11:729600/1497600/schedutil cpu2:1420800/1497600/schedutil cpu3:1420800/1497600/schedutil cpu4:729600/1497600/schedutil cpu5:1420800/1497600/schedutil cpu6:729600/1497600/schedutil cpu7:1420800/1497600/schedutil cpu8:1344000/1497600/schedutil cpu9:1420800/1497600/schedutil   (cpu: cur/max kHz/governor)
emc (memory) clock: (unreadable: /sys/kernel/debug/bpmp/debug/clk/emc/rate)
fan pwm (0-255): 255
over-current events (oc1,oc2,oc3): 0,0,0
jetson_clocks: clocks are locked only if gpu cur == max above while idle

## Thermals (C)
cpu-thermal=47 soc0-thermal=44 soc1-thermal=45 soc2-thermal=43 tj-thermal=47 iwlwifi_1=37 

## Memory
               total        used        free      shared  buff/cache   available
Mem:           62841       39499       13455          37        9886       22641
Swap:          31420           0       31420
tegrastats sample: 10-09-2026 17:59:03 RAM 39950/62842MB (lfb 63x4MB) SWAP 0/31421MB (cached 0MB) CPU [0%@729,1%@729,1%@729,0%@729,3%@729,0%@729,1%@729,3%@729,1%@729,0%@729,0%@729,1%@729] GR3D_FREQ 0% cpu@47.843C iwlwifi_1@37C soc2@43.75C soc0@44.937C tj@47.625C soc1@45.5C VDD_GPU_SOC 2175mW/2175mW VDD_CPU_CV 241mW/241mW VIN_SYS_5V0 4193mW/4193mW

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
nvidia-cuda-nvrtc-cu12                   12.9.86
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
nvidia--Cosmos-Reason2-2B: revision 9ce19a195e423419c349abfc86fd07178b230561  size 4.6G

## vLLM server
up on :8000, serving: "id":"cosmos-reason2-2b" "root":"nvidia/Cosmos-Reason2-2B" "max_model_len":8192 "id":"modelperm-b84a37d44318b398" 
command: /home/nvidia/LeHoangNamKhanh/VLM-Bench/.venv-vllm/bin/python3 /home/nvidia/LeHoangNamKhanh/VLM-Bench/.venv-vllm/bin/vllm serve nvidia/Cosmos-Reason2-2B --served-model-name cosmos-reason2-2b --host 127.0.0.1 --port 8000 --max-model-len 8192 --gpu-memory-utilization 0.5 --reasoning-parser qwen3 --limit-mm-per-prompt {"image": 5, "video": 1} --media-io-kwargs {"video": {"num_frames": -1}} --no-enable-prefix-caching
INFO 10-09 17:55:34 [utils.py:233] non-default args: {'model_tag': 'nvidia/Cosmos-Reason2-2B', 'host': '127.0.0.1', 'model': 'nvidia/Cosmos-Reason2-2B', 'max_model_len': 8192, 'served_model_name': ['cosmos-reason2-2b'], 'reasoning_parser': 'qwen3', 'gpu_memory_utilization': 0.5, 'enable_prefix_caching': False, 'limit_mm_per_prompt': {'image': 5, 'video': 1}, 'media_io_kwargs': {'video': {'num_fram
INFO 10-09 17:55:37 [model.py:555] Resolved architecture: Qwen3VLForConditionalGeneration
INFO 10-09 17:55:37 [model.py:1680] Using max model len 8192
INFO 10-09 17:55:37 [vllm.py:840] Asynchronous scheduling is enabled.
INFO 10-09 17:56:48 [cuda.py:423] Using backend AttentionBackendEnum.FLASH_ATTN for vit attention
INFO 10-09 17:56:48 [vllm.py:840] Asynchronous scheduling is enabled.
INFO 10-09 17:56:49 [cuda.py:368] Using FLASH_ATTN attention backend out of potential backends: ['FLASH_ATTN', 'FLASHINFER', 'TRITON_ATTN', 'FLEX_ATTENTION'].
INFO 10-09 17:56:55 [gpu_model_runner.py:4879] Model loading took 4.24 GiB memory and 5.530881 seconds
INFO 10-09 17:57:29 [monitor.py:53] torch.compile took 30.37 s in total
INFO 10-09 17:57:52 [gpu_worker.py:440] Available KV cache memory: 27.9 GiB
INFO 10-09 17:57:52 [gpu_worker.py:455] CUDA graph memory profiling is enabled (default since v0.21.0). The current --gpu-memory-utilization=0.5000 is equivalent to --gpu-memory-utilization=0.4974 without CUDA graph memory profiling. To maintain the same effective KV cache size as before, increase --gpu-memory-utilization to 0.5026. To disable, set VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS=0.
INFO 10-09 17:57:52 [kv_cache_utils.py:1711] GPU KV cache size: 261,216 tokens
INFO 10-09 17:57:52 [kv_cache_utils.py:1716] Maximum concurrency for 8,192 tokens per request: 31.89x
INFO 10-09 17:58:11 [gpu_model_runner.py:6133] Graph capturing finished in 11 secs, took 0.64 GiB
INFO 10-09 17:58:11 [core.py:299] init engine (profile, create kv cache, warmup model) took 76.38 s (compilation: 30.37 s)

## Other GPU / heavy processes
    PID USER     %CPU %MEM     ELAPSED COMMAND
  16858 nvidia   41.1  3.1       02:58 VLLM::EngineCor
  16715 nvidia   21.2  2.4       03:42 vllm
   2099 nvidia    0.6  0.4       50:06 gnome-shell
   2340 nvidia    0.3  0.1       50:04 gnome-software
   1353 root      0.0  0.1       50:10 dockerd
   2552 nvidia    0.0  0.1       50:03 tracker-miner-f
   2251 root      1.2  0.1       50:04 packagekitd

## Network
wifi: ESSID:"phone-hotspot" Bit Rate=117 Mb/s Signal level=-58 dBm   ip: 10.0.0.12/24

## Code and config
git: da05c2b
2dca6f4a9afa vlm_bench/answers.py
a0e413526ecd vlm_bench/cli.py
047ab6981eff vlm_bench/colab_glue.py
d410841bc483 vlm_bench/config.py
00cbdb08c950 vlm_bench/cosmos_backend.py
54f5d44a5269 vlm_bench/environment.py
505b6af01c53 vlm_bench/frames.py
314c0af374bf vlm_bench/hf_vlm_backend.py
471ae41c7812 vlm_bench/__init__.py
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
de960c3441d3 scripts/run_orin_suite.sh
bd44d87d8608 scripts/run_orin_vllm.sh
330aa580d105 scripts/run_test_suite.sh
e4d770f452c9 scripts/serve_vllm.sh
8b94263c033c scripts/setup_orin.sh
f897611be96e scripts/setup_orin_vllm.sh
a536a27700cb scripts/snapshot_env.sh
47c367609782 labels/clips.csv
### config/orin-vllm-cosmos-reason2-2b.yaml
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
      input_mode: "images"
    - name: "cosmos-reason2-2b"
      max_tokens: 512
      input_mode: "video"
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

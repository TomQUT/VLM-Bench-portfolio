# VLM Bench

Benchmarks vision-language models on mining hazard footage. Each video is
cut into sliding windows of consecutive frames; every window is sent to each
model with two prompts (free-text and strict JSON) and timing is recorded.

Models:

- `qwen3.5:4b` via ollama
- NVIDIA Cosmos 3 Edge (reasoner tower only, gated on Hugging Face)

Runs on an NVIDIA Orin AGX (Docker, recommended), any Linux machine, or
Google Colab.

## Layout

```
vlm_bench/            shared package (config, frames, backends, runner, CLI)
colab/                Colab notebook wrapper
config/               default / colab / orin / orin-docker YAML configs
Dockerfile            vlm-bench image (ollama client, no CUDA)
Dockerfile.cosmos-edge  vlm-bench-cosmos image (NVIDIA l4t-pytorch base)
docker-compose.yml    ollama + vlm-bench + vlm-bench-cosmos services
data/videos/          input videos (sample clip included)
```

## Quick start: Orin AGX with Docker

Prerequisites on the Orin: Docker and the Compose plugin, with `nvidia` as
the default runtime (`docker info | grep -i "default runtime"`).

1. Clone the repo (read-only deploy key recommended for unattended boards):

   ```bash
   git clone git@github.com:TomQUT/VLM-Bench-portfolio.git ~/vlm-bench
   cd ~/vlm-bench
   ```

2. Build the images. Cosmos Edge needs the `BASE_TAG` that matches your
   JetPack/L4T version; see the
   [NGC l4t-pytorch tags](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/l4t-pytorch).

   ```bash
   docker compose build vlm-bench
   docker compose build vlm-bench-cosmos --build-arg BASE_TAG=<your-tag>
   ```

3. Put videos in `data/videos/` (a sample clip is already there).

4. Start ollama and pull the model (once):

   ```bash
   docker compose up -d ollama
   docker compose exec ollama ollama pull qwen3.5:4b
   ```

5. Run the ollama benchmark:

   ```bash
   docker compose run --rm vlm-bench run --config config/orin-docker.yaml --videos /data/videos
   ```

   Results: `data/results/window_results.json`.

6. Cosmos Edge (gated model; accept the license at
   <https://huggingface.co/nvidia/Cosmos3-Edge> first). Run from a real
   terminal so the device-code login can print its URL and code:

   ```bash
   docker compose run --rm vlm-bench-cosmos setup-cosmos-edge --config config/orin-docker.yaml
   docker compose run --rm vlm-bench-cosmos run-cosmos-edge --config config/orin-docker.yaml --videos /data/videos
   ```

   The HF login is kept in the `hf_cache` volume, so you log in once.
   Results: `data/results/cosmos_edge_results.json`.

7. Stop when done:

   ```bash
   docker compose exec ollama ollama stop qwen3.5:4b
   docker compose down
   ```

## Jetson AGX Orin without Docker

The lab's Orin has no Docker, so it runs bare metal from one folder, no sudo:
`scripts/setup_orin.sh` once, then `scripts/run_orin_suite.sh`. Board quirks
(clock reset, torch/libcudss, power modes, over-current throttling), how to
run and monitor it, and first results: [docs/orin-agx.md](docs/orin-agx.md).

## Running without Docker (bare metal)

Requires Python 3 (the Docker images use 3.12), ffmpeg, and (for Cosmos Edge) a CUDA-enabled torch.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e .                 # ollama path
pip install -e ".[cosmos-edge]"  # also Cosmos Edge deps

vlm-bench setup-ollama --config config/orin.yaml
vlm-bench run --config config/orin.yaml --videos data/videos
vlm-bench setup-cosmos-edge --config config/orin.yaml
vlm-bench run-cosmos-edge --config config/orin.yaml --videos data/videos
```

Without installing, `python -m vlm_bench.cli ...` from the repo root works
the same way.

On Jetson, do not `pip install torch` from PyPI; it has no Jetson CUDA
support. Install NVIDIA's JetPack-matched wheel first. The CLI refuses to run
Cosmos Edge without a CUDA-enabled torch and says so.

## Colab

Upload `colab/vlm_bench_colab.py` and the `vlm_bench/` folder into
`MyDrive/vlm-bench/`, then in a notebook:

```python
from google.colab import drive
drive.mount('/content/drive')
import sys; sys.path.append('/content/drive/MyDrive/vlm-bench')
import vlm_bench_colab as vb

vb.setup()
videos = vb.upload_videos()
vb.run_window_benchmark(videos=videos)

vb.setup_cosmos_edge()
vb.run_cosmos_edge_benchmark(videos=videos)
vb.unload_cosmos_edge()
```

## CLI reference

| Command | What it does |
|---|---|
| `setup-ollama` | Installs ollama, starts the server, pulls configured models. |
| `run` | Runs every configured ollama model over the videos. |
| `unload-ollama` | Evicts configured models from VRAM. |
| `setup-cosmos-edge` | Checks HF login and dependencies, smoke-tests a load. |
| `run-cosmos-edge` | Loads Cosmos Edge, runs the benchmark, frees VRAM. |

Common flags: `--config`, `--videos` (file, folder, or comma-separated list),
`--fps`, `--window-size`, `--stride`, `--force-extract`, `--out`.

## Configuration

Config files are YAML or JSON. Anything omitted falls back to the built-in
defaults in `vlm_bench/config.py`. See `config/default.yaml` for every key.

Key settings:

- `ollama.models`: list of `{name, max_tokens}`. Reasoning models need a
  larger `max_tokens`, or their output is cut off mid-thought.
- `cosmos_edge.max_tokens`: default 2048. 1024 truncated about one call in five.
- `benchmark.fps`, `window_size`, `stride`: a 10 s clip at fps=2 gives 20
  frames and 18 windows (`window_size=3`, `stride=1`).

## Output

Each run writes a JSON list of records, one per (model, prompt, window):
`response`, `wall_s`, `gen_tokens`, `tok_per_s`, `ok`, and `error` on failure.
A summary of mean wall time per call is printed at the end.

## Troubleshooting

- **`HTTP 400 ... exceed_context_size_error`**: the model's context window
  is too small for `window_size` full-resolution frames. Use a smaller
  window or a model with a larger context.
- **Cosmos Edge runs on CPU / "CUDA not available"**: the torch build is
  wrong for the platform. In Docker, check that `BASE_TAG` matches JetPack.
- **`pip install` refused (externally-managed-environment)**: use the venv
  in the bare-metal steps above.
- **Output files owned by root**: the Docker images run as uid 1000. If your
  host user has a different uid, change it in both Dockerfiles.
- **Frames not re-extracted after changing fps**: pass `--force-extract`.

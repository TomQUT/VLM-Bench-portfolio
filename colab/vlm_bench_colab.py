#!/usr/bin/env python3
"""
vlm_bench_colab.py — thin Colab notebook wrapper around the vlm_bench
package (see ../vlm_bench/ and ../config/colab.yaml). All the actual logic
— config, frame extraction, ollama, Cosmos Edge, the benchmark loop — now
lives in that package, shared with the Orin/Jetson deployment (see
../vlm_bench/cli.py and ../config/orin.yaml). This file only exists to keep
the notebook API you already have (`import vlm_bench_colab as vb;
vb.setup()`) working unchanged.

ONE-TIME SETUP (do this once):
1. In Google Drive, create a folder: MyDrive/vlm-bench
2. Upload BOTH of these into it, keeping the vlm_bench/ folder intact:
     - colab/vlm_bench_colab.py   (this file)
     - vlm_bench/                 (the whole package folder, unchanged)

EVERY COLAB SESSION — 3 cells:

    # cell 1
    from google.colab import drive
    drive.mount('/content/drive')
    import sys; sys.path.append('/content/drive/MyDrive/vlm-bench')
    import vlm_bench_colab as vb

    # cell 2  (installs ollama, starts the server, restores/pulls models,
    #          syncs them back to Drive so next runtime is fast)
    vb.setup()

    # cell 3a — upload video(s) straight from your computer this session,
    # saved into MyDrive/vlm-bench/videos/ so they persist too:
    videos = vb.upload_videos()
    vb.run_window_benchmark(videos=videos, window_size=3, stride=1)

    # cell 3b — or just point at any path you already have (Drive-mounted
    # or uploaded to /content/ some other way):
    vb.run_window_benchmark(videos="/content/drive/MyDrive/vlm-bench/videos", window_size=3, stride=1)

Notes:
- Use a GPU runtime: Runtime > Change runtime type > T4/L4/A100. setup()
  prints whether a GPU was detected.
- The 4 models together are ~15 GB on disk — make sure your Drive account
  has room before the first run (that's when the cost gets paid; every
  run after that just restores from Drive instead of re-downloading).
- Frames extracted from each video are cached under
  MyDrive/vlm-bench/frames/<video-name>/ so re-running the same video
  doesn't re-run ffmpeg (pass force_extract=True to redo it, e.g. after
  changing fps).
- A window never spans two different videos.
- Results are written incrementally to
  MyDrive/vlm-bench/results/window_results.json so a Colab disconnect
  doesn't lose progress.
- Every default here (models, fps, window size, token budgets, paths) comes
  from vlm_bench/config.py's DEFAULT_CONFIG, overridden below for Colab's
  Drive layout. Edit the `overrides` dict a few lines down to change any of
  it, or pass your own config file: `vb.use_config("/path/to/your.yaml")`.

OPTIONAL — NVIDIA Cosmos 3 Edge, REASONER TOWER ONLY (4B, ~2.7B active in the
text tower, bf16, on-device Cosmos-3 model):
    vb.setup_cosmos_edge()            # opt-in: gated model, needs a Hugging
                                       # Face account — accept the license
                                       # once on the model page, then this
                                       # opens a device-code login (visit a
                                       # URL, type in a short code — no token
                                       # ever gets pasted into the notebook)
                                       # before installing transformers>=5.15.0
                                       # and loading just the reasoner tower.
    vb.run_cosmos_edge_benchmark(videos=videos, window_size=3, stride=1)
    vb.unload_cosmos_edge()           # free the VRAM back up when done

This one is NOT an ollama model — no GGUF build exists for it. It's loaded
in-process via `transformers` (AutoModelForImageTextToText), which as of
transformers 5.15.0 integrates ONLY the Reasoner tower (a 28-block
Llama-compatible text decoder + SigLIP2 vision encoder) — the diffusion
Generator/VAE/action-head weights that make up the rest of the omni
checkpoint are a separate `diffusers` component and are never downloaded or
loaded here. Kept out of setup()/run_window_benchmark()/MODELS on purpose
since it's a different stack (transformers, not ollama). Don't run it at
the same time as heavy ollama traffic on a 16GB card — call
vb.unload_ollama_models() first, or vb.unload_cosmos_edge() before going
back to the ollama models.
"""
from vlm_bench import colab_glue, cosmos_backend, ollama_backend
from vlm_bench.config import load_config
from vlm_bench.frames import resolve_videos
from vlm_bench.runner import run_benchmark

# Colab's Drive layout, applied on top of vlm_bench's built-in defaults
# (models, fps, window size, token budgets — see vlm_bench/config.py).
# config/colab.yaml documents the same values for the CLI path; this is the
# in-notebook equivalent so this file doesn't depend on any other upload.
_config = load_config(overrides={
    "platform": "colab",
    "paths": {
        "root": "/content/drive/MyDrive/vlm-bench",
        "ollama_models_dir": "/root/.ollama/models",
        "ollama_models_cache_dir": "/content/drive/MyDrive/vlm-bench/ollama_models",
    },
    "ollama": {
        "log_path": "/content/ollama_serve.log",
    },
})

# Kept alive across notebook cells, same as the old module-level globals —
# a Colab kernel is one long-lived process, so this is safe here in a way it
# wouldn't be for the one-process-per-command CLI (see vlm_bench/cli.py).
_cosmos_backend = None


def use_config(path):
    """
    <summary>Swaps in a different config file instead of the built-in
    Colab defaults. Call before setup().</summary>
    <param name="path">Path to a YAML or JSON config file.</param>
    """
    global _config
    _config = load_config(path)


def setup(sync_drive=True):
    colab_glue.mount_drive(_config.paths)

    models_cache_dir = None
    if sync_drive:
        models_cache_dir = _config.paths.ollama_models_cache_dir

    ollama_backend.install()
    ollama_backend.start_server(_config.ollama.url, _config.paths.ollama_models_dir, _config.ollama.log_path)
    ollama_backend.ensure_models(_config.ollama.models, _config.paths.ollama_models_dir, models_cache_dir)
    print("\nSetup complete.")


def upload_videos(dest_dir=None):
    """
    <summary>Opens Colab's file picker and saves the selected files into
    MyDrive/vlm-bench/videos/ (or dest_dir).</summary>
    <param name="dest_dir">Optional destination directory override.</param>
    <returns>List of saved file paths.</returns>
    """
    return colab_glue.upload_videos(dest_dir or _config.paths.videos_dir)


def unload_ollama_models():
    """
    <summary>Evicts all configured ollama models from VRAM immediately,
    instead of waiting out keep_alive — call before loading Cosmos Edge
    on the same card.</summary>
    """
    ollama_backend.unload_all(_config.ollama.models, _config.ollama.url)


def run_window_benchmark(videos=None, fps=None, window_size=None, stride=None,
                          out_name="window_results.json", force_extract=False):
    """
    <summary>Runs every configured ollama model over a sliding window of
    frames per video, writing one combined results file.</summary>
    <param name="videos">None (default MyDrive/vlm-bench/videos), a
    single path, a folder of clips, or a list of either.</param>
    <param name="fps">Frame extraction rate override.</param>
    <param name="window_size">Frames per window override.</param>
    <param name="stride">Frames between window starts override.</param>
    <param name="out_name">Results file name.</param>
    <param name="force_extract">Re-extract frames even if cached.</param>
    <returns>List of result records.</returns>
    """
    video_paths = resolve_videos(videos, _config.paths.videos_dir)
    backends = [
        ollama_backend.OllamaBackend(spec.name, spec.max_tokens, _config.ollama.url)
        for spec in _config.ollama.models
    ]
    out_path = f"{_config.paths.results_dir}/{out_name}"
    return run_benchmark(
        backends, video_paths,
        fps=fps or _config.benchmark.fps,
        window_size=window_size or _config.benchmark.window_size,
        stride=stride or _config.benchmark.stride,
        frames_dir=_config.paths.frames_dir,
        out_path=out_path,
        force_extract=force_extract,
    )


def setup_cosmos_edge(dtype=None):
    """
    <summary>Logs into Hugging Face via device-code auth (no token typed
    or pasted), then loads the Cosmos 3 Edge reasoner. Gated — accept the
    license once on huggingface.co/nvidia/Cosmos3-Edge.</summary>
    <param name="dtype">Torch dtype override, e.g. "bfloat16".</param>
    """
    global _cosmos_backend
    cosmos_backend.hf_login()
    cosmos_backend.ensure_torch_with_cuda()
    cosmos_backend.ensure_transformers()
    _cosmos_backend = cosmos_backend.CosmosEdgeBackend(
        _config.cosmos_edge.model_id, _config.cosmos_edge.max_tokens, dtype or _config.cosmos_edge.dtype,
    )
    _cosmos_backend.load()
    print("\nCosmos 3 Edge setup complete.")


def run_cosmos_edge_benchmark(videos=None, fps=None, window_size=None, stride=None,
                               out_name="cosmos_edge_results.json", force_extract=False):
    """
    <summary>Same windowed benchmark as run_window_benchmark(), against
    the in-process Cosmos 3 Edge reasoner instead of ollama. Call
    setup_cosmos_edge() first. Writes to its own results file.</summary>
    <param name="videos">None (default MyDrive/vlm-bench/videos), a
    single path, a folder of clips, or a list of either.</param>
    <param name="fps">Frame extraction rate override.</param>
    <param name="window_size">Frames per window override.</param>
    <param name="stride">Frames between window starts override.</param>
    <param name="out_name">Results file name.</param>
    <param name="force_extract">Re-extract frames even if cached.</param>
    <returns>List of result records.</returns>
    """
    if _cosmos_backend is None:
        raise RuntimeError("Cosmos 3 Edge reasoner isn't loaded — call setup_cosmos_edge() first.")
    video_paths = resolve_videos(videos, _config.paths.videos_dir)
    out_path = f"{_config.paths.results_dir}/{out_name}"
    return run_benchmark(
        [_cosmos_backend], video_paths,
        fps=fps or _config.benchmark.fps,
        window_size=window_size or _config.benchmark.window_size,
        stride=stride or _config.benchmark.stride,
        frames_dir=_config.paths.frames_dir,
        out_path=out_path,
        force_extract=force_extract,
    )


def unload_cosmos_edge():
    """
    <summary>Frees the Cosmos 3 Edge reasoner's VRAM (e.g. before running
    the ollama models on the same 16GB card).</summary>
    """
    global _cosmos_backend
    if _cosmos_backend is not None:
        _cosmos_backend.unload()
        _cosmos_backend = None


if __name__ == "__main__":
    setup()
    run_window_benchmark()

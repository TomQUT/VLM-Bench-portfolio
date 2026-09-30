"""Command-line entry point for the VLM hazard-reasoning benchmark pipeline.
Deployable as-is on an Orin/Jetson board, a plain Linux dev machine, or a
server — anywhere Python + ffmpeg + (ollama and/or a CUDA GPU) are available.
For Google Colab notebooks, see colab/vlm_bench_colab.py instead, which
wraps this same package with a notebook-friendly API.

Examples:
    python -m vlm_bench.cli setup-ollama --config config/orin.yaml
    python -m vlm_bench.cli run --config config/orin.yaml --videos /data/clips
    python -m vlm_bench.cli unload-ollama --config config/orin.yaml
    python -m vlm_bench.cli setup-cosmos-edge --config config/orin.yaml
    python -m vlm_bench.cli run-cosmos-edge --config config/orin.yaml --videos /data/clips

Note on Cosmos Edge and the CLI: each `python -m vlm_bench.cli ...` call is
its own process, so a model loaded by one command is gone by the time the
next command starts — 'setup-cosmos-edge' only verifies login/dependencies
and smoke-tests a load+unload; 'run-cosmos-edge' loads it, runs the
benchmark, and unloads it again, all in one process. For a long-lived
session that keeps the reasoner loaded across multiple calls (like the
Colab notebook does across cells), import vlm_bench.cosmos_backend directly
from a Python/Jupyter session instead of going through this CLI.
"""
import argparse
import os

from vlm_bench import colab_glue, cosmos_backend, ollama_backend
from vlm_bench.config import load_config
from vlm_bench.frames import resolve_videos
from vlm_bench.runner import run_benchmark


def _build_parser():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--config", default=None,
                         help="Path to a YAML or JSON config file (see config/default.yaml).")
    parser.add_argument("--videos", default=None,
                         help="Video file, folder, or comma-separated list of either. "
                              "Defaults to <root>/videos from the config.")
    parser.add_argument("--fps", type=int, default=None, help="Override benchmark.fps.")
    parser.add_argument("--window-size", type=int, default=None, help="Override benchmark.window_size.")
    parser.add_argument("--stride", type=int, default=None, help="Override benchmark.stride.")
    parser.add_argument("--force-extract", action="store_true", help="Re-extract frames even if cached.")
    parser.add_argument("--out", default=None,
                         help="Results file name, written under <results_dir>/. "
                              "Defaults to window_results.json / cosmos_edge_results.json.")

    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("setup-ollama", help="Install ollama, start the server, pull/restore the configured models.")
    subparsers.add_parser("run", help="Run the benchmark over every configured ollama model.")
    subparsers.add_parser("unload-ollama", help="Evict all configured ollama models from VRAM.")
    subparsers.add_parser("setup-cosmos-edge", help="Verify Hugging Face login and dependencies, smoke-test loading the reasoner.")
    subparsers.add_parser("run-cosmos-edge", help="Load the Cosmos 3 Edge reasoner, run the benchmark, then free its VRAM.")
    return parser


def _split_videos_arg(videos_arg):
    if videos_arg is None:
        return None
    if "," not in videos_arg:
        return videos_arg  # a single path, not a comma-separated list

    video_paths = []
    for one_path in videos_arg.split(","):
        video_paths.append(one_path.strip())
    return video_paths


def _apply_cli_overrides(config, args):
    if args.fps is not None:
        config.benchmark.fps = args.fps
    if args.window_size is not None:
        config.benchmark.window_size = args.window_size
    if args.stride is not None:
        config.benchmark.stride = args.stride
    if args.force_extract:
        config.benchmark.force_extract = True
    return config


def main(argv=None):
    parser = _build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    config = _apply_cli_overrides(config, args)
    print(f"platform: {config.platform}   root: {config.paths.root}")

    if config.platform == "colab":
        colab_glue.mount_drive(config.paths)

    if args.command == "setup-ollama":
        ollama_backend.install()
        ollama_backend.start_server(config.ollama.url, config.paths.ollama_models_dir, config.ollama.log_path)
        ollama_backend.ensure_models(config.ollama.models, config.paths.ollama_models_dir, config.paths.ollama_models_cache_dir)
        print("\nSetup complete.")
        return

    if args.command == "unload-ollama":
        ollama_backend.unload_all(config.ollama.models, config.ollama.url)
        return

    if args.command == "run":
        video_paths = resolve_videos(_split_videos_arg(args.videos), config.paths.videos_dir)
        video_names = []
        for video_path in video_paths:
            video_names.append(os.path.basename(video_path))
        print(f"{len(video_paths)} video(s): {video_names}")
        backends = [
            ollama_backend.OllamaBackend(spec.name, spec.max_tokens, config.ollama.url)
            for spec in config.ollama.models
        ]
        out_path = os.path.join(config.paths.results_dir, args.out or "window_results.json")
        run_benchmark(
            backends, video_paths,
            fps=config.benchmark.fps, window_size=config.benchmark.window_size,
            stride=config.benchmark.stride, frames_dir=config.paths.frames_dir,
            out_path=out_path, force_extract=config.benchmark.force_extract,
        )
        return

    if args.command == "setup-cosmos-edge":
        cosmos_backend.hf_login()
        cosmos_backend.ensure_torch_with_cuda()
        cosmos_backend.ensure_transformers()
        backend = cosmos_backend.CosmosEdgeBackend(
            config.cosmos_edge.model_id, config.cosmos_edge.max_tokens, config.cosmos_edge.dtype,
        )
        backend.load()
        backend.unload()
        print("\nCosmos 3 Edge environment check passed (loaded and unloaded cleanly).")
        print("Note: this CLI is one process per command, so the loaded model doesn't")
        print("persist between commands — 'run-cosmos-edge' loads it again itself.")
        return

    if args.command == "run-cosmos-edge":
        video_paths = resolve_videos(_split_videos_arg(args.videos), config.paths.videos_dir)
        cosmos_backend.hf_login()
        cosmos_backend.ensure_torch_with_cuda()
        cosmos_backend.ensure_transformers()
        backend = cosmos_backend.CosmosEdgeBackend(
            config.cosmos_edge.model_id, config.cosmos_edge.max_tokens, config.cosmos_edge.dtype,
        )
        backend.load()
        out_path = os.path.join(config.paths.results_dir, args.out or "cosmos_edge_results.json")
        try:
            run_benchmark(
                [backend], video_paths,
                fps=config.benchmark.fps, window_size=config.benchmark.window_size,
                stride=config.benchmark.stride, frames_dir=config.paths.frames_dir,
                out_path=out_path, force_extract=config.benchmark.force_extract,
            )
        finally:
            backend.unload()
        return

    parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

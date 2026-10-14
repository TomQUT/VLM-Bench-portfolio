"""Command-line entry point for the VLM hazard-reasoning benchmark pipeline.
Runs on an Orin/Jetson board, a plain Linux machine, or a server — anywhere
Python + ffmpeg + (ollama and/or a CUDA GPU) are available. For Colab, use
colab/vlm_bench_colab.py instead.

Examples:
    python -m vlm_bench.cli setup-ollama --config config/orin.yaml
    python -m vlm_bench.cli run --config config/orin.yaml --videos /data/clips
    python -m vlm_bench.cli run-live --config config/orin-qwen35-4b.yaml --videos data/videos --out orin-qwen35-4b-live.json
    python -m vlm_bench.cli unload-ollama --config config/orin.yaml
    python -m vlm_bench.cli setup-cosmos-edge --config config/orin.yaml
    python -m vlm_bench.cli run-cosmos-edge --config config/orin.yaml --videos /data/clips
    python -m vlm_bench.cli run-vllm --config config/orin-vllm-cosmos-reason2-2b.yaml
    python -m vlm_bench.cli run-hf --config config/orin-hf-cosmos-reason2-2b-video.yaml

Cosmos Edge note: each CLI call is its own process, so a loaded model is
gone by the next command. 'setup-cosmos-edge' only verifies login and
dependencies; 'run-cosmos-edge' loads, runs, and unloads in one process.
For a long-lived session (loaded once, reused across calls, like the Colab
notebook does across cells), import vlm_bench.cosmos_backend directly from
a Python/Jupyter session instead.
"""
import argparse
import os

from vlm_bench import colab_glue, cosmos_backend, hf_vlm_backend, ollama_backend, vllm_backend
from vlm_bench.config import load_config
from vlm_bench.frames import resolve_videos
from vlm_bench.live import run_live
from vlm_bench.runner import run_benchmark


def build_parser():
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--config", default=None,
                        help="Path to a YAML or JSON config file (see config/default.yaml).")
    shared.add_argument("--videos", default=None,
                        help="Video file, folder, or comma-separated list. Defaults to <root>/videos.")
    shared.add_argument("--fps", type=int, default=None, help="Override benchmark.fps.")
    shared.add_argument("--window-size", type=int, default=None, help="Override benchmark.window_size.")
    shared.add_argument("--stride", type=int, default=None, help="Override benchmark.stride.")
    shared.add_argument("--frame-height", type=int, default=None,
                        help="Override benchmark.frame_height, e.g. 480 to send 854x480 frames.")
    shared.add_argument("--force-extract", action="store_true", help="Re-extract frames even if cached.")
    shared.add_argument("--out", default=None, help="Results file name, written under <results_dir>/.")

    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("setup-ollama", parents=[shared],
                          help="Install ollama, start the server, pull/restore the configured models.")
    subparsers.add_parser("run", parents=[shared],
                          help="Run the benchmark over every configured ollama model.")
    live = subparsers.add_parser("run-live", parents=[shared],
                                 help="Play each clip in real time as a camera feed; measure detection delay.")
    live.add_argument("--labels", default="labels/clips.csv", help="Hazard onset labels.")
    subparsers.add_parser("unload-ollama", parents=[shared],
                          help="Evict all configured ollama models from VRAM.")
    subparsers.add_parser("run-vllm", parents=[shared],
                          help="Run the benchmark over every configured model on a running vLLM server.")
    subparsers.add_parser("run-hf", parents=[shared],
                          help="Load the hf_vlm model with transformers, run it on images or video, free its VRAM.")
    subparsers.add_parser("setup-cosmos-edge", parents=[shared],
                          help="Verify Hugging Face login and dependencies, smoke-test loading the reasoner.")
    subparsers.add_parser("run-cosmos-edge", parents=[shared],
                          help="Load the Cosmos 3 Edge reasoner, run the benchmark, then free its VRAM.")
    return parser


def split_videos_arg(videos_arg):
    if videos_arg is None or "," not in videos_arg:
        return videos_arg
    return [one_path.strip() for one_path in videos_arg.split(",")]


def apply_cli_overrides(config, args):
    if args.fps is not None:
        config.benchmark.fps = args.fps
    if args.window_size is not None:
        config.benchmark.window_size = args.window_size
    if args.stride is not None:
        config.benchmark.stride = args.stride
    if args.frame_height is not None:
        config.benchmark.frame_height = args.frame_height
    if args.force_extract:
        config.benchmark.force_extract = True
    return config


def results_path(config, args, default_name):
    return os.path.join(config.paths.results_dir, args.out or default_name)


def video_paths_for(config, args):
    video_paths = resolve_videos(split_videos_arg(args.videos), config.paths.videos_dir)
    names = [os.path.basename(path) for path in video_paths]
    print(f"{len(video_paths)} video(s): {names}")
    return video_paths


def cosmos_backend_for(config):
    return cosmos_backend.CosmosEdgeBackend(
        config.cosmos_edge.model_id, config.cosmos_edge.max_tokens, config.cosmos_edge.dtype,
    )


def prepare_cosmos_environment(model_id):
    # Weights already on disk (e.g. a shared ~/models folder) need no login.
    if not os.path.isdir(model_id):
        cosmos_backend.hf_login()
    cosmos_backend.ensure_torch_with_cuda()
    cosmos_backend.ensure_transformers()


def run_ollama(config, args):
    video_paths = video_paths_for(config, args)
    backends = [
        ollama_backend.OllamaBackend(spec.name, spec.max_tokens, config.ollama.url, spec.num_ctx)
        for spec in config.ollama.models
    ]
    run_benchmark(
        backends, video_paths,
        fps=config.benchmark.fps, window_size=config.benchmark.window_size,
        stride=config.benchmark.stride, frames_dir=config.paths.frames_dir,
        out_path=results_path(config, args, "window_results.json"),
        force_extract=config.benchmark.force_extract,
        frame_height=config.benchmark.frame_height,
    )


def run_ollama_live(config, args):
    video_paths = video_paths_for(config, args)
    backends = [
        ollama_backend.OllamaBackend(spec.name, spec.max_tokens, config.ollama.url, spec.num_ctx)
        for spec in config.ollama.models
    ]
    run_live(
        backends, video_paths,
        fps=config.benchmark.fps, window_size=config.benchmark.window_size,
        frames_dir=config.paths.frames_dir,
        out_path=results_path(config, args, "live_results.json"),
        labels_path=args.labels,
        force_extract=config.benchmark.force_extract,
        frame_height=config.benchmark.frame_height,
    )


def run_vllm(config, args):
    video_paths = video_paths_for(config, args)
    backends = [vllm_backend.VllmBackend(spec.name, spec.max_tokens, config.vllm.url, spec.input_mode,
                                         fps=config.benchmark.fps)
                for spec in config.vllm.models]
    if not backends:
        raise SystemExit("No vllm.models in the config; nothing to run.")
    run_benchmark(
        backends, video_paths,
        fps=config.benchmark.fps, window_size=config.benchmark.window_size,
        stride=config.benchmark.stride, frames_dir=config.paths.frames_dir,
        out_path=results_path(config, args, "vllm_results.json"),
        force_extract=config.benchmark.force_extract,
        frame_height=config.benchmark.frame_height,
    )


def run_cosmos(config, args):
    video_paths = video_paths_for(config, args)
    prepare_cosmos_environment(config.cosmos_edge.model_id)
    backend = cosmos_backend_for(config)
    backend.load()
    try:
        run_benchmark(
            [backend], video_paths,
            fps=config.benchmark.fps, window_size=config.benchmark.window_size,
            stride=config.benchmark.stride, frames_dir=config.paths.frames_dir,
            out_path=results_path(config, args, "cosmos_edge_results.json"),
            force_extract=config.benchmark.force_extract,
            frame_height=config.benchmark.frame_height,
        )
    finally:
        backend.unload()


def run_hf(config, args):
    video_paths = video_paths_for(config, args)
    prepare_cosmos_environment(config.hf_vlm.model_id)
    backend = hf_vlm_backend.HfVlmBackend(
        config.hf_vlm.model_id, config.hf_vlm.max_tokens, config.hf_vlm.dtype,
        config.hf_vlm.input_mode, fps=config.benchmark.fps,
    )
    backend.load()
    try:
        run_benchmark(
            [backend], video_paths,
            fps=config.benchmark.fps, window_size=config.benchmark.window_size,
            stride=config.benchmark.stride, frames_dir=config.paths.frames_dir,
            out_path=results_path(config, args, "hf_vlm_results.json"),
            force_extract=config.benchmark.force_extract,
            frame_height=config.benchmark.frame_height,
        )
    finally:
        backend.unload()


def check_cosmos(config):
    prepare_cosmos_environment(config.cosmos_edge.model_id)
    backend = cosmos_backend_for(config)
    backend.load()
    backend.unload()
    print("\nCosmos 3 Edge check passed: loaded and unloaded cleanly.")
    print("Each CLI call is its own process, so 'run-cosmos-edge' loads the model again.")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    config = apply_cli_overrides(load_config(args.config), args)
    print(f"platform: {config.platform}   root: {config.paths.root}")
    if config.platform == "colab":
        colab_glue.mount_drive(config.paths)

    if args.command == "setup-ollama":
        ollama_backend.install()
        ollama_backend.start_server(config.ollama.url, config.paths.ollama_models_dir, config.ollama.log_path)
        ollama_backend.ensure_models(config.ollama.models, config.paths.ollama_models_dir,
                                     config.paths.ollama_models_cache_dir)
        print("\nSetup complete.")
    elif args.command == "unload-ollama":
        ollama_backend.unload_all(config.ollama.models, config.ollama.url)
    elif args.command == "run":
        run_ollama(config, args)
    elif args.command == "run-live":
        run_ollama_live(config, args)
    elif args.command == "run-vllm":
        run_vllm(config, args)
    elif args.command == "run-hf":
        run_hf(config, args)
    elif args.command == "setup-cosmos-edge":
        check_cosmos(config)
    elif args.command == "run-cosmos-edge":
        run_cosmos(config, args)
    else:
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()

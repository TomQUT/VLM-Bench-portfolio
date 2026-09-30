"""
<summary>
Platform-agnostic VLM hazard-reasoning benchmark pipeline. Shared by the
Colab notebook wrapper (colab/vlm_bench_colab.py) and the CLI (cli.py) for
Orin/Jetson or any other Linux machine.
</summary>
<remarks>
config.py: Config dataclasses + load_config().
environment.py: platform detection, shell helper, GPU info.
frames.py: video -> frames -> sliding windows.
prompts.py: the two hazard-reasoning prompt templates.
ollama_backend.py: install/serve/pull ollama models, OllamaBackend.
cosmos_backend.py: Cosmos 3 Edge reasoner-only, CosmosEdgeBackend.
runner.py: the shared benchmark loop, drives any backend.
report.py: mean-wall-time summary.
colab_glue.py: Colab-only helpers (Drive mount, upload).
cli.py: command-line entry point.
</remarks>
"""

__version__ = "2.0.0"

"""vlm_bench — platform-agnostic VLM hazard-reasoning benchmark pipeline.

Shared by the Google Colab notebook wrapper (colab/vlm_bench_colab.py) and
direct CLI/deployment use on an NVIDIA Orin/Jetson board or any other Linux
machine (see vlm_bench/cli.py and the config/ folder for example configs).

Layout:
    config.py          -- Config dataclasses + load_config()
    environment.py      -- platform detection, shell helper, GPU info
    frames.py            -- video -> frames -> sliding windows
    prompts.py            -- the two hazard-reasoning prompt templates
    ollama_backend.py      -- install/serve/pull ollama models, OllamaBackend
    cosmos_backend.py       -- Cosmos 3 Edge reasoner-only, CosmosEdgeBackend
    runner.py                -- the shared benchmark loop, drives any backend
    report.py                  -- quick mean-wall-time summary
    colab_glue.py               -- Colab-only helpers (Drive mount, upload)
    cli.py                        -- command-line entry point
"""

__version__ = "2.0.0"

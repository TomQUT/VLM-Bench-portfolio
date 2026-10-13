"""Config for the pipeline: platform-specific values live here, not in backend code."""
import json
import os
from dataclasses import dataclass

from vlm_bench.environment import detect_platform


DEFAULT_CONFIG = {
    "platform": "auto",  # "auto" | "colab" | "orin" | "generic"
    "paths": {
        "root": "./vlm-bench-data",
        # Leave any of these null/None to derive it as "<root>/<name>".
        "videos_dir": None,
        "frames_dir": None,
        "results_dir": None,
        "ollama_models_dir": None,
        # A second, longer-lived copy of ollama_models_dir to restore from
        # and back up to (used on Colab, where ollama_models_dir lives on
        # the ephemeral runtime disk). Leave null where ollama_models_dir is
        # already persistent storage (e.g. an Orin board's local disk).
        "ollama_models_cache_dir": None,
    },
    "ollama": {
        "url": "http://127.0.0.1:11434",
        "log_path": "/tmp/ollama_serve.log",
        "models": [
            {"name": "qwen3.5:4b", "max_tokens": 512, "num_ctx": 8192},
        ],
    },
    "vllm": {
        # A vLLM server you start separately (see docs/orin-agx.md); `run-vllm`
        # only talks to it. Each name must match the server's --served-model-name.
        "url": "http://127.0.0.1:8000",
        "models": [],
    },
    "hf_vlm": {
        # A transformers VLM run in-process, fed each window as N images or
        # as one N-frame video ("images" | "video"). Gated models need the
        # Hugging Face login that setup-cosmos-edge does.
        "model_id": "nvidia/Cosmos-Reason2-2B",
        "max_tokens": 512,
        "dtype": "bfloat16",
        "input_mode": "images",
    },
    "cosmos_edge": {
        "enabled": True,
        "model_id": "nvidia/Cosmos3-Edge",
        # 1024 clipped ~1 in 5 real calls mid-reasoning; 2048 gives headroom
        # without being reckless about wall-clock time.
        "max_tokens": 2048,
        "dtype": "bfloat16",
    },
    "benchmark": {
        "fps": 2,
        "window_size": 3,
        "stride": 1,
        "force_extract": False,
        # Scale frames to this height (aspect kept) before sending; null = source size.
        "frame_height": None,
    },
}


def _deep_merge(base, override):
    """Recursively merges override into base; a config file only lists what it changes."""
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _load_config_file(path):
    with open(path) as config_file:
        text = config_file.read()
    if path.endswith(".json"):
        return json.loads(text)
    try:
        import yaml
    except ImportError:
        raise RuntimeError(
            f"{path} looks like YAML but PyYAML isn't installed. "
            "Run `pip install pyyaml`, or write your config as .json instead."
        )
    return yaml.safe_load(text)


@dataclass
class OllamaModelSpec:
    name: str
    max_tokens: int
    num_ctx: int


@dataclass
class Paths:
    root: str
    videos_dir: str
    frames_dir: str
    results_dir: str
    ollama_models_dir: str
    ollama_models_cache_dir: str  # or None


@dataclass
class OllamaConfig:
    url: str
    log_path: str
    models: list  # list[OllamaModelSpec]


@dataclass
class VllmModelSpec:
    name: str
    max_tokens: int
    input_mode: str  # "images" | "video"


@dataclass
class VllmConfig:
    url: str
    models: list  # list[VllmModelSpec]


@dataclass
class HfVlmConfig:
    model_id: str
    max_tokens: int
    dtype: str
    input_mode: str


@dataclass
class CosmosEdgeConfig:
    enabled: bool
    model_id: str
    max_tokens: int
    dtype: str


@dataclass
class BenchmarkSettings:
    fps: int
    window_size: int
    stride: int
    force_extract: bool
    frame_height: int  # or None


@dataclass
class Config:
    platform: str
    paths: Paths
    ollama: OllamaConfig
    vllm: VllmConfig
    hf_vlm: HfVlmConfig
    cosmos_edge: CosmosEdgeConfig
    benchmark: BenchmarkSettings


def load_config(path=None, overrides=None):
    """Builds a Config: defaults, deep-merged with path, then with overrides."""
    config_dict = dict(DEFAULT_CONFIG)
    if path is not None:
        config_dict = _deep_merge(config_dict, _load_config_file(path))
    if overrides is not None:
        config_dict = _deep_merge(config_dict, overrides)

    platform_name = config_dict["platform"]
    if platform_name == "auto":
        platform_name = detect_platform()

    raw_paths = config_dict["paths"]
    root = raw_paths["root"]
    paths = Paths(
        root=root,
        videos_dir=raw_paths["videos_dir"] or os.path.join(root, "videos"),
        frames_dir=raw_paths["frames_dir"] or os.path.join(root, "frames"),
        results_dir=raw_paths["results_dir"] or os.path.join(root, "results"),
        ollama_models_dir=raw_paths["ollama_models_dir"] or os.path.join(root, "ollama_models"),
        ollama_models_cache_dir=raw_paths["ollama_models_cache_dir"],
    )

    raw_ollama = config_dict["ollama"]
    ollama_models = []
    for raw_model in raw_ollama["models"]:
        ollama_models.append(OllamaModelSpec(name=raw_model["name"], max_tokens=raw_model["max_tokens"],
                                       num_ctx=raw_model.get("num_ctx", 8192)))

    ollama = OllamaConfig(
        url=raw_ollama["url"],
        log_path=raw_ollama["log_path"],
        models=ollama_models,
    )

    raw_vllm = config_dict["vllm"]
    vllm = VllmConfig(
        url=raw_vllm["url"],
        models=[VllmModelSpec(name=m["name"], max_tokens=m["max_tokens"], input_mode=m.get("input_mode", "images"))
                for m in raw_vllm["models"]],
    )

    raw_hf_vlm = config_dict["hf_vlm"]
    hf_vlm = HfVlmConfig(
        model_id=raw_hf_vlm["model_id"],
        max_tokens=raw_hf_vlm["max_tokens"],
        dtype=raw_hf_vlm["dtype"],
        input_mode=raw_hf_vlm["input_mode"],
    )

    raw_cosmos_edge = config_dict["cosmos_edge"]
    cosmos_edge = CosmosEdgeConfig(
        enabled=raw_cosmos_edge["enabled"],
        model_id=raw_cosmos_edge["model_id"],
        max_tokens=raw_cosmos_edge["max_tokens"],
        dtype=raw_cosmos_edge["dtype"],
    )

    raw_benchmark = config_dict["benchmark"]
    benchmark = BenchmarkSettings(
        fps=raw_benchmark["fps"],
        window_size=raw_benchmark["window_size"],
        stride=raw_benchmark["stride"],
        force_extract=raw_benchmark["force_extract"],
        frame_height=raw_benchmark["frame_height"],
    )

    return Config(
        platform=platform_name,
        paths=paths,
        ollama=ollama,
        vllm=vllm,
        hf_vlm=hf_vlm,
        cosmos_edge=cosmos_edge,
        benchmark=benchmark,
    )

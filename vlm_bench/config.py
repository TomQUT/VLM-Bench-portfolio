"""
<summary>
Configuration for the benchmark pipeline: everything that differs between
Colab, an Orin board, and a plain Linux machine lives here, not scattered
through backend code.
</summary>
<remarks>
Load a file with load_config(path=...), pass overrides directly with
load_config(overrides=...), or call load_config() for the built-in
defaults. See config/default.yaml, config/colab.yaml, config/orin.yaml.
</remarks>
"""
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
            {"name": "qwen3.5:4b", "max_tokens": 512},
        ],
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
    },
}


def _deep_merge(base, override):
    """
    <summary>Merges override into base, recursing into nested dicts so a
    config file only has to mention the keys it wants to change.</summary>
    <param name="base">Base dict.</param>
    <param name="override">Dict of values to merge in.</param>
    <returns>New merged dict.</returns>
    """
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


@dataclass
class Config:
    platform: str
    paths: Paths
    ollama: OllamaConfig
    cosmos_edge: CosmosEdgeConfig
    benchmark: BenchmarkSettings


def load_config(path=None, overrides=None):
    """
    <summary>Builds a Config from DEFAULT_CONFIG, deep-merged with the file
    at path (if given) and then with overrides (if given, applied last).</summary>
    <param name="path">Optional path to a YAML or JSON config file.</param>
    <param name="overrides">Optional dict of values to merge in last.</param>
    <returns>A Config instance.</returns>
    """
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
        ollama_models.append(OllamaModelSpec(name=raw_model["name"], max_tokens=raw_model["max_tokens"]))

    ollama = OllamaConfig(
        url=raw_ollama["url"],
        log_path=raw_ollama["log_path"],
        models=ollama_models,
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
    )

    return Config(
        platform=platform_name,
        paths=paths,
        ollama=ollama,
        cosmos_edge=cosmos_edge,
        benchmark=benchmark,
    )

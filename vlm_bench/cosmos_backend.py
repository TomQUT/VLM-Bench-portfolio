"""Cosmos 3 Edge reasoner tower, loaded in-process via transformers.

Gated on Hugging Face. hf_login() uses a device-code flow, so no token is
typed or pasted anywhere.
"""
import sys
import time
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version

from vlm_bench.environment import run_shell

TORCH_MISSING = (
    "PyTorch is not installed.\n"
    "  Colab / x86 Linux: pip install torch\n"
    "  Orin / Jetson: install NVIDIA's JetPack-matched wheel, see\n"
    "  https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/"
)
CPU_ONLY_WARNING = (
    "WARNING: torch.cuda.is_available() is False. Cosmos 3 Edge will run on CPU. "
    "On an Orin, this usually means the generic PyPI torch wheel is installed."
)


def _package_at_least(package_name, minimum_version):
    from packaging.version import Version

    try:
        installed = installed_version(package_name)
    except PackageNotFoundError:
        return False, None
    return Version(installed) >= Version(minimum_version), installed


def ensure_huggingface_hub(min_version="1.0.0"):
    satisfied, installed = _package_at_least("huggingface_hub", min_version)
    if satisfied:
        print(f"huggingface_hub {installed} satisfies >={min_version}.")
        return
    if installed:
        print(f"huggingface_hub {installed} is older than {min_version}; upgrading.")
    run_shell(f"{sys.executable} -m pip install -q -U huggingface_hub")


def hf_login(force=False):
    ensure_huggingface_hub()
    from huggingface_hub import interpreter_login

    interpreter_login(skip_if_logged_in=not force)


def ensure_torch_with_cuda():
    try:
        import torch
    except ImportError:
        raise RuntimeError(TORCH_MISSING)
    if not torch.cuda.is_available():
        print(CPU_ONLY_WARNING)


def ensure_transformers(min_version="5.15.0"):
    satisfied, installed = _package_at_least("transformers", min_version)
    if satisfied:
        print(f"transformers {installed} satisfies >={min_version}.")
        return
    if installed:
        print(f"transformers {installed} is older than {min_version}; upgrading.")
    run_shell(f'{sys.executable} -m pip install -q -U "transformers>={min_version}"')


class CosmosEdgeBackend:
    def __init__(self, model_id, max_tokens, dtype="bfloat16"):
        self.name = model_id
        self.max_tokens = max_tokens
        self.dtype = dtype
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        print(f"Loading {self.name} ...")
        self.processor = AutoProcessor.from_pretrained(self.name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.name, dtype=getattr(torch, self.dtype), device_map="auto",
        )
        print("Loaded.")

    def unload(self):
        if self.model is None:
            return
        import torch

        self.model = None
        self.processor = None
        torch.cuda.empty_cache()
        print("Unloaded.")

    def warm_up(self, frame_paths):
        self._generate("hi", frame_paths, max_tokens=8)

    def call(self, prompt_text, frame_paths):
        return self._generate(prompt_text, frame_paths, self.max_tokens)

    def _generate(self, prompt_text, frame_paths, max_tokens):
        if self.model is None:
            raise RuntimeError("Cosmos 3 Edge is not loaded. Call load() first.")

        inputs = self._build_inputs(prompt_text, frame_paths)
        output_ids, wall_seconds = self._timed_generate(inputs, max_tokens)

        prompt_length = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][prompt_length:]
        gen_tokens = int(generated_ids.shape[0])
        peak_mem_gb = self._peak_memory_gb()

        return {
            "response": self.processor.decode(generated_ids, skip_special_tokens=True),
            "wall_s": round(wall_seconds, 2),
            "gen_tokens": gen_tokens,
            "tok_per_s": round(gen_tokens / wall_seconds, 2) if wall_seconds > 0 else None,
            "peak_mem_gb": peak_mem_gb,
            "extra_note": f"peak {peak_mem_gb}GB",
        }

    def _build_inputs(self, prompt_text, frame_paths):
        from PIL import Image

        content = []
        for frame_path in frame_paths:
            image = Image.open(frame_path).convert("RGB")
            content.append({"type": "image", "image": image})
        content.append({"type": "text", "text": prompt_text})

        messages = [{"role": "user", "content": content}]
        return self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)

    def _timed_generate(self, inputs, max_tokens):
        import torch

        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            # Greedy decoding, explicitly — don't rely on the checkpoint's default
            # generation_config, which may ship do_sample=True. Matches the ollama
            # backend's temperature=0: same input should give the same call out.
            output_ids = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
        torch.cuda.synchronize()
        return output_ids, time.time() - start

    def _peak_memory_gb(self):
        import torch

        return round(torch.cuda.max_memory_allocated() / 1e9, 2)

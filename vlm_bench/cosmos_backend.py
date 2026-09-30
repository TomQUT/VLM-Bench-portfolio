"""Cosmos 3 Edge reasoner tower only, loaded via transformers; gated on HF login."""
import sys
import time
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as installed_version

from vlm_bench.environment import run_shell


def _package_version_at_least(package_name, minimum_version):
    from packaging.version import Version
    try:
        have = installed_version(package_name)
    except PackageNotFoundError:
        return False, None
    return Version(have) >= Version(minimum_version), have


def ensure_huggingface_hub(min_version="1.0.0"):
    """Upgrades huggingface_hub if it predates the device-code login flow."""
    satisfied, have = _package_version_at_least("huggingface_hub", min_version)
    if satisfied:
        print(f"huggingface_hub {have} already satisfies >={min_version}.")
        return
    if have:
        print(f"huggingface_hub {have} is older than {min_version} — upgrading ...")
    run_shell(f"{sys.executable} -m pip install -q -U huggingface_hub")


def hf_login(force=False):
    """Device-code HF login for the gated checkpoint; skips if already logged in."""
    ensure_huggingface_hub()
    from huggingface_hub import interpreter_login
    interpreter_login(skip_if_logged_in=not force)


def ensure_torch_with_cuda():
    """Verifies torch has CUDA support; refuses with instructions if not."""
    try:
        import torch
    except ImportError:
        raise RuntimeError(
            "PyTorch isn't installed.\n"
            "  - Colab / x86 Linux: pip install torch\n"
            "  - Orin / Jetson: install NVIDIA's JetPack-matched wheel, see\n"
            "    https://docs.nvidia.com/deeplearning/frameworks/install-pytorch-jetson-platform/\n"
            "    (a plain `pip install torch` there silently gives you a CPU-only build)"
        )
    if not torch.cuda.is_available():
        print("WARNING: torch.cuda.is_available() is False — Cosmos Edge will run on "
              "CPU and be extremely slow. If this is an Orin board, you likely have the "
              "generic PyPI torch wheel instead of NVIDIA's JetPack-matched one.")


def ensure_transformers(min_version="5.15.0"):
    """Upgrades transformers if older than min_version (5.15.0+ ships Cosmos Edge)."""
    satisfied, have = _package_version_at_least("transformers", min_version)
    if satisfied:
        print(f"transformers {have} already satisfies >={min_version}.")
        return
    if have:
        print(f"transformers {have} is older than {min_version} — upgrading ...")
    else:
        print(f"Installing transformers>={min_version} ...")
    run_shell(f'{sys.executable} -m pip install -q -U "transformers>={min_version}"')


class CosmosEdgeBackend:
    """Cosmos 3 Edge reasoner; implements warm_up(frame_paths) and call(prompt_text, frame_paths)."""

    def __init__(self, model_id, max_tokens, dtype="bfloat16"):
        self.name = model_id
        self.max_tokens = max_tokens
        self.dtype = dtype
        self.model = None
        self.processor = None

    def load(self):
        if self.model is not None:
            print("Cosmos 3 Edge reasoner already loaded.")
            return

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        print(f"Loading {self.name} (reasoner tower only) ...")
        self.processor = AutoProcessor.from_pretrained(self.name)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.name, dtype=getattr(torch, self.dtype), device_map="auto",
        )
        print("Cosmos 3 Edge reasoner loaded.")

    def unload(self):
        if self.model is None:
            return
        import torch
        self.model = None
        self.processor = None
        torch.cuda.empty_cache()
        print("Cosmos 3 Edge reasoner unloaded — VRAM freed.")

    def warm_up(self, frame_paths):
        self._generate("hi", frame_paths, max_tokens=8)

    def call(self, prompt_text, frame_paths):
        return self._generate(prompt_text, frame_paths, self.max_tokens)

    def _generate(self, prompt_text, frame_paths, max_tokens):
        if self.model is None:
            raise RuntimeError("Cosmos 3 Edge reasoner not loaded — call .load() first.")

        import torch
        from PIL import Image

        # Order matters: prompts.py tells the model frame 1 is earliest.
        window_images = []
        for frame_path in frame_paths:
            image = Image.open(frame_path)
            image = image.convert("RGB")
            window_images.append(image)

        # One "image" block per frame, then a "text" block with the prompt.
        message_content = []
        for image in window_images:
            message_content.append({"type": "image", "image": image})
        message_content.append({"type": "text", "text": prompt_text})

        messages = [{"role": "user", "content": message_content}]

        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        ).to(self.model.device)

        torch.cuda.synchronize()
        start_time = time.time()
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=max_tokens)
        torch.cuda.synchronize()
        wall_seconds = time.time() - start_time

        # generate() returns prompt + generated tokens; slice off the prompt.
        prompt_token_count = inputs["input_ids"].shape[1]
        full_output_ids = output_ids[0]
        generated_ids = full_output_ids[prompt_token_count:]

        response_text = self.processor.decode(generated_ids, skip_special_tokens=True)
        gen_tokens = int(generated_ids.shape[0])
        peak_mem_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

        tok_per_s = None
        if wall_seconds > 0:
            tok_per_s = round(gen_tokens / wall_seconds, 2)

        return {
            "response": response_text,
            "wall_s": round(wall_seconds, 2),
            "gen_tokens": gen_tokens,
            "tok_per_s": tok_per_s,
            "peak_mem_gb": peak_mem_gb,
            "extra_note": f"peak {peak_mem_gb}GB",
        }

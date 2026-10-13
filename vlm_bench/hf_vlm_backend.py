"""A Hugging Face transformers VLM (e.g. Cosmos-Reason2-2B) fed a window as images or as one video."""
import time

from vlm_bench.cosmos_backend import CosmosEdgeBackend

# Room for any window at full resolution, so video mode never downsizes
# frames on its own; benchmark.frame_height is the one resolution setting.
VIDEO_PIXEL_BUDGET = 64 * 1280 * 736


class _FirstTokenTimer:
    """Stopping criterion that only records when the first new token appears."""

    def __init__(self):
        self.first_token_at = None

    def __call__(self, input_ids, scores, **kwargs):
        import torch

        if self.first_token_at is None:
            torch.cuda.synchronize()
            self.first_token_at = time.time()
        return torch.zeros(input_ids.shape[0], dtype=torch.bool, device=input_ids.device)


class HfVlmBackend(CosmosEdgeBackend):
    """input_mode "images" sends N images; "video" sends one N-frame clip at the extraction fps."""

    def __init__(self, model_id, max_tokens, dtype="bfloat16", input_mode="images", fps=2):
        super().__init__(model_id, max_tokens, dtype)
        if input_mode not in ("images", "video"):
            raise ValueError(f"input_mode must be 'images' or 'video', got {input_mode!r}")
        self.input_mode = input_mode
        self.fps = fps
        self.name = f"{model_id} ({input_mode})"
        self.model_id = model_id

    def load(self):
        if self.model is not None:
            return
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        print(f"Loading {self.model_id} ...")
        self.processor = AutoProcessor.from_pretrained(self.model_id)
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, dtype=getattr(torch, self.dtype), device_map="auto",
        )
        print("Loaded.")

    def _generate(self, prompt_text, frame_paths, max_tokens):
        import torch

        if self.model is None:
            raise RuntimeError(f"{self.model_id} is not loaded. Call load() first.")

        inputs = self._build_inputs(prompt_text, frame_paths)
        timer = _FirstTokenTimer()
        torch.cuda.synchronize()
        start = time.time()
        with torch.no_grad():
            output_ids = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False,
                                             stopping_criteria=[timer])
        torch.cuda.synchronize()
        wall_s = time.time() - start

        prompt_length = inputs["input_ids"].shape[1]
        generated_ids = output_ids[0][prompt_length:]
        gen_tokens = int(generated_ids.shape[0])
        prefill_s = (timer.first_token_at or start) - start
        gen_s = wall_s - prefill_s
        peak_mem_gb = self._peak_memory_gb()
        return {
            "response": self.processor.decode(generated_ids, skip_special_tokens=True),
            "wall_s": round(wall_s, 2),
            "prompt_tokens": int(prompt_length),
            "vision_tokens": self._vision_token_count(inputs),
            "prompt_eval_s": round(prefill_s, 2),
            "gen_tokens": gen_tokens,
            "gen_s": round(gen_s, 2),
            "tok_per_s": round((gen_tokens - 1) / gen_s, 2) if gen_tokens > 1 and gen_s > 0 else None,
            "peak_mem_gb": peak_mem_gb,
            "input_mode": self.input_mode,
            "extra_note": f"{self.input_mode}, peak {peak_mem_gb}GB",
        }

    def _vision_token_count(self, inputs):
        """Tokens the window costs after the encoder's 2x2 merge, from the grid sizes."""
        grid = inputs.get("video_grid_thw") if self.input_mode == "video" else inputs.get("image_grid_thw")
        if grid is None:
            return None
        return int(grid.prod(dim=-1).sum().item()) // 4

    def _build_inputs(self, prompt_text, frame_paths):
        if self.input_mode == "images":
            return super()._build_inputs(prompt_text, frame_paths)

        from PIL import Image
        from transformers.video_utils import VideoMetadata

        frames = [Image.open(path).convert("RGB") for path in frame_paths]
        messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": prompt_text}]}]
        text = self.processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        # Exact window, real timestamps: no resampling, and fps given so the
        # processor doesn't fall back to assuming 24 fps.
        metadata = VideoMetadata(total_num_frames=len(frames), fps=self.fps,
                                 width=frames[0].width, height=frames[0].height,
                                 frames_indices=list(range(len(frames))))
        return self.processor(
            text=[text], videos=[frames], video_metadata=[metadata], do_sample_frames=False,
            cap_pixels_per_frame=False,
            size={"shortest_edge": 128 * 32 * 32, "longest_edge": VIDEO_PIXEL_BUDGET},
            return_tensors="pt",
        ).to(self.model.device)

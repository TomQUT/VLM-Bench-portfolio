"""The vLLM backend: calls a running vLLM server's OpenAI-compatible chat API."""
import base64
import json
import os
import subprocess
import tempfile
import time
import urllib.request

# Same budget as hf_vlm_backend: video mode never downsizes frames on its own.
VIDEO_PIXEL_BUDGET = 64 * 1280 * 736


def _image_part(path):
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


# Lossless encodings, in order of preference; not every ffmpeg build has libx264.
VIDEO_ENCODINGS = [
    ("mp4", "video/mp4", ["-c:v", "libx264", "-qp", "0", "-pix_fmt", "yuv444p"]),
    ("mkv", "video/x-matroska", ["-c:v", "ffv1"]),
]


def _video_part(frame_paths, fps):
    """The window as one lossless clip at the extraction fps, so frame times are real."""
    with tempfile.TemporaryDirectory() as tmp:
        for i, path in enumerate(frame_paths):
            os.symlink(os.path.abspath(path), os.path.join(tmp, f"{i:04d}.png"))
        for extension, mime_type, codec_args in VIDEO_ENCODINGS:
            clip = os.path.join(tmp, f"window.{extension}")
            encoded_ok = subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps),
                 "-i", os.path.join(tmp, "%04d.png"), *codec_args, clip],
            ).returncode == 0
            if encoded_ok:
                with open(clip, "rb") as clip_file:
                    encoded = base64.b64encode(clip_file.read()).decode()
                return {"type": "video_url", "video_url": {"url": f"data:{mime_type};base64,{encoded}"}}
    raise RuntimeError("ffmpeg could not encode the window with libx264 or ffv1")


class VllmBackend:
    """One model served by vLLM; input_mode "images" sends N images, "video" one N-frame clip."""

    def __init__(self, model_name, max_tokens, server_url, input_mode="images", fps=2):
        if input_mode not in ("images", "video"):
            raise ValueError(f"input_mode must be 'images' or 'video', got {input_mode!r}")
        self.name = f"{model_name} ({input_mode})"
        self.model_name = model_name
        self.max_tokens = max_tokens
        self.server_url = server_url.rstrip("/")
        self.input_mode = input_mode
        self.fps = fps

    def warm_up(self, frame_paths):
        # The server loads the model at startup; this pays the first-request
        # costs (CUDA graphs, image processor) before the first timed call.
        self._stream("hi", frame_paths, max_tokens=8, timeout_s=1800)

    def call(self, prompt_text, frame_paths):
        raw = self._stream(prompt_text, frame_paths, self.max_tokens, timeout_s=2400)
        # Streaming gives time to first token, which stands in for ollama's
        # prompt_eval_s (image encoding + prefill); the rest is generation.
        gen_s = raw["wall_s"] - raw["first_token_s"] if raw["first_token_s"] is not None else 0.0
        gen_tokens = raw["usage"].get("completion_tokens") or 0
        tok_per_s = round((gen_tokens - 1) / gen_s, 2) if gen_tokens > 1 and gen_s > 0 else None
        return {
            "response": raw["content"],
            "thinking": raw["reasoning"],
            "wall_s": round(raw["wall_s"], 2),
            "load_s": 0.0,
            "prompt_tokens": raw["usage"].get("prompt_tokens"),
            "prompt_eval_s": round(raw["first_token_s"] or 0.0, 2),
            "gen_tokens": gen_tokens,
            "gen_s": round(gen_s, 2),
            "tok_per_s": tok_per_s,
            "input_mode": self.input_mode,
            "extra_note": f"{self.input_mode} ({raw['finish_reason']})",
        }

    def _stream(self, prompt_text, frame_paths, max_tokens, timeout_s):
        if self.input_mode == "video":
            media = [_video_part(frame_paths, self.fps)]
        else:
            media = [_image_part(p) for p in frame_paths]
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": media + [{"type": "text", "text": prompt_text}]}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
            # Matches the ollama backend's think=False.
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if self.input_mode == "video":
            # Every frame of the clip, at its own resolution (the server also
            # needs --media-io-kwargs '{"video": {"num_frames": -1}}').
            payload["mm_processor_kwargs"] = {
                "do_sample_frames": False,
                "size": {"shortest_edge": 128 * 32 * 32, "longest_edge": VIDEO_PIXEL_BUDGET},
            }
        request = urllib.request.Request(
            f"{self.server_url}/v1/chat/completions", data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        content, reasoning, usage, finish_reason, first_token_s = [], [], {}, None, None
        start_time = time.time()
        with urllib.request.urlopen(request, timeout=timeout_s) as response:
            for raw_line in response:
                line = raw_line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[len("data:"):])
                usage = chunk.get("usage") or usage
                for choice in chunk.get("choices", []):
                    delta = choice.get("delta", {})
                    text = delta.get("content") or ""
                    thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    if (text or thought) and first_token_s is None:
                        first_token_s = time.time() - start_time
                    content.append(text)
                    reasoning.append(thought)
                    finish_reason = choice.get("finish_reason") or finish_reason
        return {"content": "".join(content), "reasoning": "".join(reasoning), "usage": usage,
                "finish_reason": finish_reason, "first_token_s": first_token_s,
                "wall_s": time.time() - start_time}

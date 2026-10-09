"""The vLLM backend: calls a running vLLM server's OpenAI-compatible chat API."""
import base64
import json
import time
import urllib.request


def _image_part(path):
    with open(path, "rb") as image_file:
        encoded = base64.b64encode(image_file.read()).decode()
    return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}}


class VllmBackend:
    """One model served by vLLM; implements warm_up(frame_paths) and call(prompt_text, frame_paths)."""

    def __init__(self, model_name, max_tokens, server_url):
        self.name = model_name
        self.max_tokens = max_tokens
        self.server_url = server_url.rstrip("/")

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
            "extra_note": f"({raw['finish_reason']})",
        }

    def _stream(self, prompt_text, frame_paths, max_tokens, timeout_s):
        payload = {
            "model": self.name,
            "messages": [{"role": "user", "content": [_image_part(p) for p in frame_paths]
                          + [{"type": "text", "text": prompt_text}]}],
            "max_tokens": max_tokens,
            "temperature": 0,
            "seed": 42,
            "stream": True,
            "stream_options": {"include_usage": True},
            # Matches the ollama backend's think=False.
            "chat_template_kwargs": {"enable_thinking": False},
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

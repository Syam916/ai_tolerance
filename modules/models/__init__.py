"""Model adapters for the hybrid annotation pipeline."""
from __future__ import annotations

import base64
import json
import os
import time
from abc import ABC, abstractmethod
from pathlib import Path


class BaseVLMAdapter(ABC):
    def __init__(self, config):
        self.config = config

    @abstractmethod
    def infer(self, image_path: str | Path, prompt: str) -> dict:
        pass

    def _safe_json_parse(self, text: str):
        text = (text or "").strip()
        # Strip markdown code fences (```json ... ``` or ``` ... ```)
        if "```" in text:
            import re as _re
            text = _re.sub(r"```(?:json)?\s*", "", text).strip().strip("`").strip()
        # 1. Try direct parse
        try:
            return json.loads(text)
        except (json.JSONDecodeError, ValueError):
            pass
        # 2. Extract first {...} JSON object from response (handles model preamble)
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except (json.JSONDecodeError, ValueError):
                pass
        return None


class NvidiaVLMAdapter(BaseVLMAdapter):
    """NVIDIA AI Endpoints — LLaMA-3.2-90B Vision."""

    BASE_URL     = "https://integrate.api.nvidia.com/v1"
    MODEL_ID     = "meta/llama-3.2-90b-vision-instruct"
    MAX_IMAGE_PX = 1120   # resize longest edge to this before encoding

    def __init__(self, config: dict):
        super().__init__(config)
        self.api_key = (
            os.getenv("NVIDIA_API_KEY")
            or config.get("NVIDIA_API_KEY", "")
        ).strip()

    def _encode_image(self, image_path: str | Path) -> str:
        import io
        from PIL import Image
        img = Image.open(str(image_path)).convert("RGB")
        w, h = img.size
        if max(w, h) > self.MAX_IMAGE_PX:
            scale = self.MAX_IMAGE_PX / max(w, h)
            img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def infer(self, image_path: str | Path, prompt: str) -> dict:
        import urllib.request
        import urllib.error

        if not self.api_key:
            return {
                "raw_output": "",
                "latency_ms": 0,
                "model_key": "nvidia_llama90b_vision",
                "error": "NVIDIA_API_KEY not set in .env",
            }

        t0 = time.time()
        try:
            img_b64 = self._encode_image(image_path)
            payload = {
                "model": self.MODEL_ID,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a JSON-only output assistant. "
                            "Your ENTIRE response must be a single valid JSON object. "
                            "Do NOT use markdown, bullet points, bold text, or any explanation. "
                            "Do NOT wrap output in ```json fences. "
                            "Output only raw JSON that can be parsed by json.loads()."
                        ),
                    },
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url",
                             "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                            {"type": "text", "text": prompt},
                        ],
                    },
                ],
                "max_tokens": 4096,
                "temperature": 0.0,
            }
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                f"{self.BASE_URL}/chat/completions",
                data=data,
                headers={
                    "Content-Type":  "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                result = json.loads(resp.read().decode("utf-8"))
                raw = result["choices"][0]["message"]["content"]
            return {
                "raw_output":  raw,
                "latency_ms":  int((time.time() - t0) * 1000),
                "model_key":   "nvidia_llama90b_vision",
                "error":       None,
            }
        except Exception as exc:
            return {
                "raw_output":  "",
                "latency_ms":  int((time.time() - t0) * 1000),
                "model_key":   "nvidia_llama90b_vision",
                "error":       str(exc),
            }


class StubAdapter(BaseVLMAdapter):
    """Fallback stub for unknown model keys (returns no items)."""

    def __init__(self, config, model_key: str):
        super().__init__(config)
        self.model_key = model_key

    def infer(self, image_path: str | Path, prompt: str) -> dict:
        return {
            "raw_output": json.dumps({"items": []}),
            "latency_ms": 0,
            "model_key":  self.model_key,
            "error":      None,
        }


def get_adapter(model_key: str, config: dict) -> BaseVLMAdapter:
    if model_key == "nvidia_llama90b_vision":
        return NvidiaVLMAdapter(config)
    return StubAdapter(config, model_key)


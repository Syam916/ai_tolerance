"""
modules/models/__init__.py
Base VLM model adapter + concrete adapters for all supported models.
"""
from __future__ import annotations

import base64
import json
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import requests
from loguru import logger


# ─────────────────────────────────────────────────────────────────────────────
# Base adapter
# ─────────────────────────────────────────────────────────────────────────────

class BaseVLMAdapter(ABC):
    """Abstract base class for all VLM adapters."""

    model_key: str = ""
    model_label: str = ""

    def __init__(self, config: dict):
        self.config = config

    @abstractmethod
    def infer(self, image_path: str | Path, prompt: str) -> dict:
        """
        Run inference on an image with a text prompt.

        Returns:
            {
                "raw_output": str,
                "latency_ms": int,
                "model_key": str,
                "error": str | None,
            }
        """

    def _encode_image(self, image_path: str | Path) -> str:
        """Base64-encode an image file."""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")

    def _safe_json_parse(self, text: str) -> Optional[dict]:
        """Attempt to parse JSON from model output. Strips markdown fences."""
        text = text.strip()
        # Strip ```json ... ``` fences
        if text.startswith("```"):
            lines = text.split("\n")
            text = "\n".join(lines[1:-1]) if len(lines) > 2 else text
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None


# ─────────────────────────────────────────────────────────────────────────────
# GPT-4o / Azure OpenAI
# ─────────────────────────────────────────────────────────────────────────────

class GPT4oAdapter(BaseVLMAdapter):
    model_key = "gpt4o"
    model_label = "GPT-4o Vision"

    def infer(self, image_path: str | Path, prompt: str) -> dict:
        api_key = self.config.get("OPENAI_API_KEY", "")
        azure_key = self.config.get("AZURE_OPENAI_API_KEY", "")
        azure_endpoint = self.config.get("AZURE_OPENAI_ENDPOINT", "")

        if azure_key and azure_endpoint:
            return self._infer_azure(image_path, prompt, azure_key, azure_endpoint)
        elif api_key:
            return self._infer_openai(image_path, prompt, api_key)
        else:
            return {"raw_output": "", "latency_ms": 0, "model_key": self.model_key,
                    "error": "No OpenAI or Azure API key configured."}

    def _infer_openai(self, image_path, prompt, api_key):
        b64 = self._encode_image(image_path)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                    ],
                }
            ],
            "max_tokens": 2048,
            "temperature": 0,
        }
        t0 = time.time()
        try:
            resp = requests.post("https://api.openai.com/v1/chat/completions", json=payload, headers=headers, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            raw = data["choices"][0]["message"]["content"]
            return {"raw_output": raw, "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": None}
        except Exception as e:
            return {"raw_output": "", "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": str(e)}

    def _infer_azure(self, image_path, prompt, api_key, endpoint):
        b64 = self._encode_image(image_path)
        deployment = self.config.get("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")
        url = f"{endpoint}/openai/deployments/{deployment}/chat/completions?api-version=2024-02-15-preview"
        headers = {"api-key": api_key, "Content-Type": "application/json"}
        payload = {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "high"}},
                    ],
                }
            ],
            "max_tokens": 2048,
            "temperature": 0,
        }
        t0 = time.time()
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            raw = data["choices"][0]["message"]["content"]
            return {"raw_output": raw, "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": None}
        except Exception as e:
            return {"raw_output": "", "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Mistral Pixtral (via Mistral API)
# ─────────────────────────────────────────────────────────────────────────────

class MistralVisionAdapter(BaseVLMAdapter):
    model_key = "mistral_vision"
    model_label = "Mistral Pixtral"

    def infer(self, image_path: str | Path, prompt: str) -> dict:
        api_key = self.config.get("MISTRAL_API_KEY", "")
        if not api_key:
            return {"raw_output": "", "latency_ms": 0, "model_key": self.model_key,
                    "error": "MISTRAL_API_KEY not configured."}

        b64 = self._encode_image(image_path)
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "pixtral-12b-2409",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": f"data:image/png;base64,{b64}"},
                    ],
                }
            ],
            "max_tokens": 2048,
            "temperature": 0,
        }
        t0 = time.time()
        try:
            resp = requests.post("https://api.mistral.ai/v1/chat/completions",
                                  json=payload, headers=headers, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            raw = data["choices"][0]["message"]["content"]
            return {"raw_output": raw, "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": None}
        except Exception as e:
            return {"raw_output": "", "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Gemma 3 Vision (via Google AI Studio / Generative Language API)
# ─────────────────────────────────────────────────────────────────────────────

class Gemma3VisionAdapter(BaseVLMAdapter):
    model_key = "gemma3_vision"
    model_label = "Gemma 3 Vision"

    def infer(self, image_path: str | Path, prompt: str) -> dict:
        api_key = self.config.get("GOOGLE_API_KEY", "")
        if not api_key:
            return {"raw_output": "", "latency_ms": 0, "model_key": self.model_key,
                    "error": "GOOGLE_API_KEY not configured."}

        b64 = self._encode_image(image_path)
        model_id = "gemma-3-27b-it"
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                    ]
                }
            ],
            "generationConfig": {"temperature": 0, "maxOutputTokens": 2048},
        }
        t0 = time.time()
        try:
            resp = requests.post(url, json=payload, timeout=120)
            resp.raise_for_status()
            data = resp.json()
            raw = data["candidates"][0]["content"]["parts"][0]["text"]
            return {"raw_output": raw, "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": None}
        except Exception as e:
            return {"raw_output": "", "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# NVIDIA Llama 3.2 90B Vision
# ─────────────────────────────────────────────────────────────────────────────

class NvidiaLlama90BVisionAdapter(BaseVLMAdapter):
    model_key = "nvidia_llama90b_vision"
    model_label = "NVIDIA Llama 3.2 90B Vision"

    def infer(self, image_path: str | Path, prompt: str) -> dict:
        api_key = self.config.get("NVIDIA_API_KEY", "")
        if not api_key:
            return {"raw_output": "", "latency_ms": 0, "model_key": self.model_key,
                    "error": "NVIDIA_API_KEY not configured."}

        b64 = self._encode_image(image_path)
        url = "https://integrate.api.nvidia.com/v1/chat/completions"
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        payload = {
            "model": "meta/llama-3.2-90b-vision-instruct",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": 2048,
            "temperature": 0,
            "top_p": 0.9,
        }

        t0 = time.time()
        try:
            resp = requests.post(url, json=payload, headers=headers, timeout=180)
            resp.raise_for_status()
            data = resp.json()
            raw = data["choices"][0]["message"]["content"]
            return {"raw_output": raw, "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": None}
        except Exception as e:
            return {"raw_output": "", "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": str(e)}


# ─────────────────────────────────────────────────────────────────────────────
# Phi-3.5 Vision & LLaVA-NeXT via Ollama (local)
# ─────────────────────────────────────────────────────────────────────────────

class OllamaVLMAdapter(BaseVLMAdapter):
    """Generic Ollama adapter for any local multimodal model."""

    def __init__(self, config: dict, model_id: str, model_key: str, model_label: str):
        super().__init__(config)
        self.model_id = model_id
        self.model_key = model_key
        self.model_label = model_label
        self.base_url = config.get("OLLAMA_BASE_URL", "http://localhost:11434")

    def infer(self, image_path: str | Path, prompt: str) -> dict:
        b64 = self._encode_image(image_path)
        url = f"{self.base_url}/api/generate"
        payload = {
            "model": self.model_id,
            "prompt": prompt,
            "images": [b64],
            "stream": False,
            "options": {"temperature": 0, "num_predict": 2048},
        }
        t0 = time.time()
        try:
            resp = requests.post(url, json=payload, timeout=300)
            resp.raise_for_status()
            data = resp.json()
            raw = data.get("response", "")
            return {"raw_output": raw, "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": None}
        except Exception as e:
            return {"raw_output": "", "latency_ms": int((time.time() - t0) * 1000),
                    "model_key": self.model_key, "error": str(e)}


class Phi35VisionAdapter(OllamaVLMAdapter):
    def __init__(self, config: dict):
        super().__init__(config, model_id="phi3.5-vision", model_key="phi35_vision",
                         model_label="Microsoft Phi-3.5 Vision")


class LLaVANextAdapter(OllamaVLMAdapter):
    def __init__(self, config: dict):
        super().__init__(config, model_id="llava:13b", model_key="llava_next",
                         model_label="LLaVA-NeXT")


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

_ADAPTER_MAP = {
    "gpt4o": GPT4oAdapter,
    "mistral_vision": MistralVisionAdapter,
    "gemma3_vision": Gemma3VisionAdapter,
    "nvidia_llama90b_vision": NvidiaLlama90BVisionAdapter,
    "phi35_vision": Phi35VisionAdapter,
    "llava_next": LLaVANextAdapter,
}


def get_adapter(model_key: str, config: dict) -> BaseVLMAdapter:
    """Instantiate the correct adapter for the given model key."""
    cls = _ADAPTER_MAP.get(model_key)
    if cls is None:
        raise ValueError(f"Unknown model key: {model_key}. Available: {list(_ADAPTER_MAP)}")
    return cls(config)

"""
LLM provider abstraction layer.

Supports:
  - Ollama     : local models via REST API
  - OpenRouter : any cloud model via OpenAI-compatible API
  - Gemini     : Google Generative AI (google-generativeai library)
"""

from __future__ import annotations
import os
import base64
from typing import Optional
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Base class
# ─────────────────────────────────────────────────────────────────────────────

class LLMProvider:
    name: str = "base"

    def chat(
        self,
        messages: list[dict],
        system: str = "",
        max_tokens: int = 1024,
        temperature: float = 0.3,
    ) -> str:
        raise NotImplementedError

    def describe_image(
        self,
        image_path: str,
        prompt: str = "Describe this image in detail. Then list 3-5 keyword tags.",
    ) -> str:
        raise NotImplementedError

    def is_available(self) -> bool:
        return True


# ─────────────────────────────────────────────────────────────────────────────
# Ollama (local)
# ─────────────────────────────────────────────────────────────────────────────

class OllamaProvider(LLMProvider):
    name = "ollama"

    def __init__(self, base_url: str = None, model: str = None):
        self.base_url = (base_url or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")).rstrip("/")
        self.model = model or os.getenv("OLLAMA_MODEL", "llama3.2")

    def is_available(self) -> bool:
        try:
            import requests
            r = requests.get(f"{self.base_url}/api/tags", timeout=3)
            return r.status_code == 200
        except Exception:
            return False

    def chat(self, messages: list[dict], system: str = "", max_tokens: int = 1024, temperature: float = 0.3) -> str:
        import requests
        payload = {
            "model": self.model,
            "messages": messages,
            "stream": False,
            "options": {"temperature": temperature, "num_predict": max_tokens},
        }
        if system:
            payload["system"] = system
        r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()

    def describe_image(self, image_path: str, prompt: str = None) -> str:
        import requests
        prompt = prompt or "Describe this image in detail. Provide a short caption and 3-5 keyword tags."
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [b64],
                }
            ],
            "stream": False,
        }
        r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
        r.raise_for_status()
        return r.json()["message"]["content"].strip()


# ─────────────────────────────────────────────────────────────────────────────
# OpenRouter (cloud, OpenAI-compatible)
# ─────────────────────────────────────────────────────────────────────────────

class OpenRouterProvider(LLMProvider):
    name = "openrouter"

    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.model = model or os.getenv("OPENROUTER_MODEL", "mistralai/mistral-7b-instruct")
        self.base_url = "https://openrouter.ai/api/v1"

    def is_available(self) -> bool:
        return bool(self.api_key and not self.api_key.startswith("your_"))

    def chat(self, messages: list[dict], system: str = "", max_tokens: int = 1024, temperature: float = 0.3) -> str:
        import requests
        all_messages = []
        if system:
            all_messages.append({"role": "system", "content": system})
        all_messages.extend(messages)

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://genai-bot.local",
        }
        payload = {
            "model": self.model,
            "messages": all_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        r = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()

    def describe_image(self, image_path: str, prompt: str = None) -> str:
        """Use vision-capable model for image description via OpenRouter."""
        import requests
        prompt = prompt or "Describe this image in detail. Provide a short caption and 3-5 keyword tags."
        with open(image_path, "rb") as f:
            b64 = base64.b64encode(f.read()).decode()
        ext = Path(image_path).suffix.lstrip(".").lower()
        mime = f"image/{ext if ext != 'jpg' else 'jpeg'}"

        # Use a vision model
        vision_model = "google/gemini-flash-1.5"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                    ],
                }
            ],
            "max_tokens": 512,
        }
        r = requests.post(f"{self.base_url}/chat/completions", json=payload, headers=headers, timeout=60)
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"].strip()


# ─────────────────────────────────────────────────────────────────────────────
# Gemini
# ─────────────────────────────────────────────────────────────────────────────

class GeminiProvider(LLMProvider):
    name = "gemini"

    def __init__(self, api_key: str = None, model: str = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

    def is_available(self) -> bool:
        return bool(self.api_key and not self.api_key.startswith("your_"))

    def _get_client(self):
        import google.generativeai as genai
        genai.configure(api_key=self.api_key)
        return genai

    def chat(self, messages: list[dict], system: str = "", max_tokens: int = 1024, temperature: float = 0.3) -> str:
        genai = self._get_client()
        import google.generativeai as genai_module

        generation_config = genai_module.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        )
        model = genai_module.GenerativeModel(
            model_name=self.model,
            system_instruction=system if system else None,
            generation_config=generation_config,
        )

        # Convert messages to Gemini format
        history = []
        last_user_msg = None
        for msg in messages:
            role = "user" if msg["role"] == "user" else "model"
            if msg == messages[-1] and msg["role"] == "user":
                last_user_msg = msg["content"]
            else:
                history.append({"role": role, "parts": [msg["content"]]})

        if not last_user_msg:
            last_user_msg = messages[-1]["content"] if messages else ""

        if history:
            chat = model.start_chat(history=history)
            response = chat.send_message(last_user_msg)
        else:
            response = model.generate_content(last_user_msg)

        return response.text.strip()

    def describe_image(self, image_path: str, prompt: str = None) -> str:
        import google.generativeai as genai_module
        from PIL import Image

        self._get_client()
        prompt = prompt or "Describe this image in detail. Provide a short caption and 3-5 keyword tags."

        generation_config = genai_module.GenerationConfig(max_output_tokens=512, temperature=0.3)
        model = genai_module.GenerativeModel(
            model_name=self.model,
            generation_config=generation_config,
        )
        img = Image.open(image_path)
        response = model.generate_content([prompt, img])
        return response.text.strip()


# ─────────────────────────────────────────────────────────────────────────────
# Factory
# ─────────────────────────────────────────────────────────────────────────────

PROVIDERS = {
    "ollama": OllamaProvider,
    "openrouter": OpenRouterProvider,
    "gemini": GeminiProvider,
}


def get_provider(name: str = None, model: str = None) -> LLMProvider:
    name = name or os.getenv("DEFAULT_LLM_PROVIDER", "ollama")
    cls = PROVIDERS.get(name.lower())
    if cls is None:
        raise ValueError(f"Unknown provider '{name}'. Choose from: {list(PROVIDERS)}")
    instance = cls()
    if model:
        instance.model = model
    return instance


def list_providers() -> dict[str, bool]:
    """Return availability status of each provider."""
    return {name: cls().is_available() for name, cls in PROVIDERS.items()}

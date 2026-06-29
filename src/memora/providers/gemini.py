from __future__ import annotations

from typing import Any

import httpx

from memora.providers.base import LLMProvider, ProviderConfig


class GeminiProvider(LLMProvider):
    BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

    def __init__(self, config: ProviderConfig | None = None):
        from memora.config import MemoraConfig
        global_cfg = MemoraConfig()
        self.config = config or ProviderConfig(
            api_key=global_cfg.provider.gemini_api_key,
            model=global_cfg.provider.gemini_model,
            timeout=global_cfg.provider.request_timeout,
        )

    @property
    def model_name(self) -> str:
        return self.config.model or "gemini-2.0-flash"

    @property
    def provider_name(self) -> str:
        return "gemini"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        if not self.config.api_key:
            raise RuntimeError("Gemini API key not set. Set GEMINI_API_KEY env var.")

        model = kwargs.get("model", self.config.model)
        url = f"{self.BASE_URL}/models/{model}:generateContent?key={self.config.api_key}"

        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            resp = await client.post(
                url,
                headers={"Content-Type": "application/json"},
                json={
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {
                        "temperature": kwargs.get("temperature", self.config.temperature),
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            candidates = data.get("candidates", [])
            if not candidates:
                raise RuntimeError(f"Gemini returned no candidates: {data}")
            return candidates[0]["content"]["parts"][0]["text"]

    async def embed(self, text: str) -> list[float]:
        if not self.config.api_key:
            raise RuntimeError("Gemini API key not set.")

        model = "text-embedding-004"
        url = f"{self.BASE_URL}/models/{model}:embedContent?key={self.config.api_key}"

        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            resp = await client.post(
                url,
                headers={"Content-Type": "application/json"},
                json={"content": {"parts": [{"text": text}]}},
            )
            resp.raise_for_status()
            data = resp.json()
            return data["embedding"]["values"]

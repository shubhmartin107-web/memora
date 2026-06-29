from __future__ import annotations

from typing import Any

import httpx

from memora.providers.base import LLMProvider, ProviderConfig


class DeepSeekProvider(LLMProvider):
    BASE_URL = "https://api.deepseek.com/v1"

    def __init__(self, config: ProviderConfig | None = None):
        from memora.config import MemoraConfig
        global_cfg = MemoraConfig()
        self.config = config or ProviderConfig(
            api_key=global_cfg.provider.deepseek_api_key,
            model=global_cfg.provider.deepseek_model,
            timeout=global_cfg.provider.request_timeout,
        )

    @property
    def model_name(self) -> str:
        return self.config.model or "deepseek-chat"

    @property
    def provider_name(self) -> str:
        return "deepseek"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        if not self.config.api_key:
            raise RuntimeError("DeepSeek API key not set. Set DEEPSEEK_API_KEY env var.")

        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            resp = await client.post(
                f"{self.BASE_URL}/chat/completions",
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": kwargs.get("model", self.config.model),
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": kwargs.get("temperature", self.config.temperature),
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["choices"][0]["message"]["content"]

    async def embed(self, text: str) -> list[float]:
        if not self.config.api_key:
            raise RuntimeError("DeepSeek API key not set.")

        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            resp = await client.post(
                f"{self.BASE_URL}/embeddings",
                headers={
                    "Authorization": f"Bearer {self.config.api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": "deepseek-embedding",
                    "input": text,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data["data"][0]["embedding"]

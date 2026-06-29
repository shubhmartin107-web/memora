from __future__ import annotations

from typing import Any

import httpx

from memora.providers.base import LLMProvider, ProviderConfig


class OllamaProvider(LLMProvider):
    def __init__(self, config: ProviderConfig | None = None):
        from memora.config import MemoraConfig
        global_cfg = MemoraConfig()
        self.config = config or ProviderConfig(
            base_url=global_cfg.provider.ollama_base_url,
            model=global_cfg.provider.ollama_model,
            timeout=global_cfg.provider.request_timeout,
        )

    @property
    def model_name(self) -> str:
        return self.config.model or "llama3.2"

    @property
    def provider_name(self) -> str:
        return "ollama"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            resp = await client.post(
                f"{self.config.base_url}/api/generate",
                json={
                    "model": kwargs.get("model", self.config.model),
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": kwargs.get("temperature", self.config.temperature),
                    },
                },
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("response", "")

    async def embed(self, text: str, **kwargs: Any) -> list[float]:
        model = kwargs.get("embedding_model", self.config.model)
        async with httpx.AsyncClient(timeout=self.config.timeout) as client:
            resp = await client.post(
                f"{self.config.base_url}/api/embeddings",
                json={"model": model, "prompt": text},
            )
            resp.raise_for_status()
            data = resp.json()
            return data.get("embedding", [])

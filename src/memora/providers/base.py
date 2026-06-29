from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class LLMProvider(ABC):
    @abstractmethod
    async def generate(self, prompt: str, **kwargs: Any) -> str:
        ...

    @abstractmethod
    async def embed(self, text: str) -> list[float]:
        ...

    @property
    @abstractmethod
    def model_name(self) -> str:
        ...

    @property
    @abstractmethod
    def provider_name(self) -> str:
        ...


@dataclass
class ProviderConfig:
    api_key: str = ""
    base_url: str = ""
    model: str = ""
    timeout: int = 60
    max_retries: int = 2
    temperature: float = 0.7


class ProviderChain(LLMProvider):
    def __init__(self, providers: list[LLMProvider], fallback_on_error: bool = True):
        self._providers = providers
        self._fallback = fallback_on_error

    @property
    def model_name(self) -> str:
        return " + ".join(p.model_name for p in self._providers) if self._providers else "none"

    @property
    def provider_name(self) -> str:
        return "chain"

    async def generate(self, prompt: str, **kwargs: Any) -> str:
        errors: list[tuple[str, Exception]] = []
        for provider in self._providers:
            try:
                return await provider.generate(prompt, **kwargs)
            except Exception as e:
                errors.append((provider.provider_name, e))
                if not self._fallback:
                    raise
        if errors:
            last = errors[-1]
            raise RuntimeError(f"All providers failed. Last error ({last[0]}): {last[1]}") from errors[-1][1]
        raise RuntimeError("No providers configured")

    async def embed(self, text: str) -> list[float]:
        errors: list[tuple[str, Exception]] = []
        for provider in self._providers:
            try:
                return await provider.embed(text)
            except Exception as e:
                errors.append((provider.provider_name, e))
                if not self._fallback:
                    raise
        if errors:
            last = errors[-1]
            msg = f"All providers failed for embedding. Last error ({last[0]}): {last[1]}"
            raise RuntimeError(msg) from errors[-1][1]
        raise RuntimeError("No providers configured")

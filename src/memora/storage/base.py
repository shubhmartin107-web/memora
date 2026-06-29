from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from memora.core.memory import MemoryItem, MemoryTier


@dataclass
class StorageQuery:
    tier: MemoryTier | None = None
    source: str | None = None
    tags: list[str] | None = None
    importance_min: float | None = None
    importance_max: float | None = None
    time_start: datetime | None = None
    time_end: datetime | None = None
    limit: int = 50
    offset: int = 0
    content_search: str | None = None
    metadata_filter: dict[str, Any] | None = None
    embedding: list[float] | None = None
    top_k: int = 10


@dataclass
class StorageResult:
    items: list[MemoryItem] = field(default_factory=list)
    total: int = 0
    query: StorageQuery | None = None


class StorageBackend(ABC):
    @abstractmethod
    async def store(self, item: MemoryItem) -> str:
        ...

    @abstractmethod
    async def get(self, item_id: str) -> MemoryItem | None:
        ...

    @abstractmethod
    async def query(self, query: StorageQuery) -> StorageResult:
        ...

    @abstractmethod
    async def delete(self, item_id: str) -> bool:
        ...

    @abstractmethod
    async def delete_many(self, item_ids: list[str]) -> int:
        ...

    @abstractmethod
    async def count(self, tier: MemoryTier | None = None) -> int:
        ...

    @abstractmethod
    async def list_tiers(self) -> list[MemoryTier]:
        ...

    @abstractmethod
    async def clear(self, tier: MemoryTier | None = None) -> None:
        ...

    @abstractmethod
    async def close(self) -> None:
        ...

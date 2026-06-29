from __future__ import annotations

from datetime import datetime
from typing import Any

from memora.config import MemoraConfig
from memora.core.memory import MemoryItem, MemoryStats, MemoryStore, MemoryTier
from memora.storage.base import StorageQuery
from memora.storage.sqlite import SQLiteBackend


class EpisodicMemory(MemoryStore):
    tier = MemoryTier.EPISODIC

    def __init__(self, config: MemoraConfig | None = None):
        from memora.config import MemoraConfig as _MemoraConfig
        self.config = config or _MemoraConfig()
        self._store = SQLiteBackend(self.config.sqlite)

    async def store_episode(
        self,
        content: Any,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
        source: str = "default",
        tags: list[str] | None = None,
        children: list[str] | None = None,
    ) -> str:
        item = MemoryItem(
            tier=MemoryTier.EPISODIC,
            content=content,
            importance=importance,
            metadata=metadata or {},
            source=source,
            tags=tags or [],
            children=children or [],
            ttl=None,
        )
        return await self._store.store(item)

    async def retrieve(
        self,
        query: str | None = None,
        tags: list[str] | None = None,
        importance_min: float | None = None,
        source: str | None = None,
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        limit: int = 20,
    ) -> list[MemoryItem]:
        q = StorageQuery(
            tier=MemoryTier.EPISODIC,
            content_search=query,
            tags=tags,
            importance_min=importance_min,
            source=source,
            time_start=time_start,
            time_end=time_end,
            limit=limit,
        )
        result = await self._store.query(q)
        return result.items

    async def get(self, item_id: str) -> MemoryItem | None:
        return await self._store.get(item_id)

    async def delete(self, item_id: str) -> bool:
        return await self._store.delete(item_id)

    async def delete_many(self, item_ids: list[str]) -> int:
        return await self._store.delete_many(item_ids)

    async def count(self) -> int:
        return await self._store.count(MemoryTier.EPISODIC)

    async def stats(self) -> MemoryStats:
        all_stats = await self._store.stats()
        all_stats.items_by_tier = {
            k: v for k, v in all_stats.items_by_tier.items()
            if k == MemoryTier.EPISODIC.value
        }
        return all_stats

    async def clear(self) -> None:
        await self._store.clear(MemoryTier.EPISODIC)

    async def compact(self, strategy: Any = None) -> int:
        from memora.compaction.strategies import TimeWindowCompaction
        strat = strategy or TimeWindowCompaction(
            time_window_minutes=self.config.compaction.time_window_minutes,
        )
        return await strat.apply(self)

    async def close(self) -> None:
        await self._store.close()

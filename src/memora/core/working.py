from __future__ import annotations

from datetime import timedelta
from typing import Any

from memora.config import MemoraConfig
from memora.core.memory import MemoryItem, MemoryStats, MemoryStore, MemoryTier
from memora.storage.base import StorageQuery
from memora.storage.sqlite import SQLiteBackend


class WorkingMemory(MemoryStore):
    tier = MemoryTier.WORKING

    def __init__(self, config: MemoraConfig | None = None):
        from memora.config import MemoraConfig as _MemoraConfig
        self.config = config or _MemoraConfig()
        self._store = SQLiteBackend(self.config.sqlite)

    async def store(
        self,
        content: Any,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
        source: str = "default",
        tags: list[str] | None = None,
        ttl_minutes: int | None = 30,
    ) -> str:
        item = MemoryItem(
            tier=MemoryTier.WORKING,
            content=content,
            importance=importance,
            metadata=metadata or {},
            source=source,
            tags=tags or [],
            ttl=timedelta(minutes=ttl_minutes) if ttl_minutes else None,
        )
        await self._auto_expire()
        return await self._store.store(item)

    async def retrieve(
        self,
        query: str | None = None,
        tags: list[str] | None = None,
        importance_min: float | None = None,
        source: str | None = None,
        limit: int = 20,
    ) -> list[MemoryItem]:
        await self._auto_expire()
        q = StorageQuery(
            tier=MemoryTier.WORKING,
            content_search=query,
            tags=tags,
            importance_min=importance_min,
            source=source,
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
        return await self._store.count(MemoryTier.WORKING)

    async def stats(self) -> MemoryStats:
        all_stats = await self._store.stats()
        all_stats.items_by_tier = {
            k: v for k, v in all_stats.items_by_tier.items()
            if k == MemoryTier.WORKING.value
        }
        return all_stats

    async def clear(self) -> None:
        await self._store.clear(MemoryTier.WORKING)

    async def compact(self, strategy: Any = None) -> int:
        await self._auto_expire()
        return 0

    async def _auto_expire(self) -> int:
        count = 0
        q = StorageQuery(tier=MemoryTier.WORKING, limit=10000)
        result = await self._store.query(q)
        expired = [item for item in result.items if item.is_expired()]
        if expired:
            await self._store.delete_many([item.id for item in expired])
            count = len(expired)
        return count

    async def close(self) -> None:
        await self._store.close()

from __future__ import annotations

from typing import Any

from memora.config import MemoraConfig
from memora.core.memory import MemoryItem, MemoryStats, MemoryStore, MemoryTier
from memora.storage.base import StorageQuery
from memora.storage.vectordb import LanceDBBackend


class SemanticMemory(MemoryStore):
    tier = MemoryTier.SEMANTIC

    def __init__(self, config: MemoraConfig | None = None):
        from memora.config import MemoraConfig as _MemoraConfig
        self.config = config or _MemoraConfig()
        self._store = LanceDBBackend(self.config.lancedb)

    async def store_concept(
        self,
        text: str,
        embedding: list[float],
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
        source: str = "default",
        tags: list[str] | None = None,
    ) -> str:
        item = MemoryItem(
            tier=MemoryTier.SEMANTIC,
            content=text,
            importance=importance,
            metadata=metadata or {},
            source=source,
            tags=tags or [],
            ttl=None,
            embedding=embedding,
        )
        return await self._store.store(item)

    async def retrieve(
        self,
        query_text: str | None = None,
        embedding: list[float] | None = None,
        tags: list[str] | None = None,
        importance_min: float | None = None,
        source: str | None = None,
        limit: int = 10,
    ) -> list[MemoryItem]:
        if embedding is not None:
            q = StorageQuery(
                tier=MemoryTier.SEMANTIC,
                embedding=embedding,
                top_k=limit,
                importance_min=importance_min,
                source=source,
            )
            result = await self._store.query(q)
            return result.items

        q = StorageQuery(
            tier=MemoryTier.SEMANTIC,
            content_search=query_text,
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
        return await self._store.count(MemoryTier.SEMANTIC)

    async def stats(self) -> MemoryStats:
        all_stats = await self._store.stats()
        all_stats.items_by_tier = {
            k: v for k, v in all_stats.items_by_tier.items()
            if k == MemoryTier.SEMANTIC.value
        }
        return all_stats

    async def clear(self) -> None:
        await self._store.clear(MemoryTier.SEMANTIC)

    async def compact(self, strategy: Any = None) -> int:
        from memora.compaction.strategies import SemanticClusteringCompaction
        strat = strategy or SemanticClusteringCompaction()
        return await strat.apply(self)

    async def search_similar(
        self,
        embedding: list[float],
        top_k: int = 10,
    ) -> list[tuple[MemoryItem, float]]:
        return await self._store.search_similar(embedding, top_k=top_k)

    async def close(self) -> None:
        await self._store.close()

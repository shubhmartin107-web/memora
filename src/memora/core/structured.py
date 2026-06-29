from __future__ import annotations

import uuid
from typing import Any

from memora.config import MemoraConfig
from memora.core.memory import MemoryItem, MemoryStats, MemoryStore, MemoryTier
from memora.storage.base import StorageQuery
from memora.storage.sqlite import SQLiteBackend


class StructuredMemory(MemoryStore):
    tier = MemoryTier.STRUCTURED

    def __init__(self, config: MemoraConfig | None = None):
        from memora.config import MemoraConfig as _MemoraConfig
        self.config = config or _MemoraConfig()
        self._store = SQLiteBackend(self.config.sqlite)

    async def store_fact(
        self,
        subject: str,
        predicate: str,
        obj: Any,
        importance: float = 0.5,
        metadata: dict[str, Any] | None = None,
        source: str = "default",
        tags: list[str] | None = None,
    ) -> str:
        content = {
            "subject": subject,
            "predicate": predicate,
            "object": obj,
        }
        item = MemoryItem(
            tier=MemoryTier.STRUCTURED,
            content=content,
            importance=importance,
            metadata=metadata or {},
            source=source,
            tags=tags or [],
            ttl=None,
        )
        return await self._store.store(item)

    async def store_entity(
        self,
        name: str,
        entity_type: str,
        properties: dict[str, Any] | None = None,
        source: str = "default",
    ) -> str:
        eid = uuid.uuid4().hex
        entity = {
            "id": eid,
            "name": name,
            "type": entity_type,
            "properties": str(properties or {}),
            "source": source,
        }
        return await self._store.store_entity(entity)

    async def store_relation(
        self,
        source_entity_id: str,
        target_entity_id: str,
        relation_type: str,
        properties: dict[str, Any] | None = None,
        source: str = "default",
    ) -> str:
        rid = uuid.uuid4().hex
        relation = {
            "id": rid,
            "source_entity_id": source_entity_id,
            "target_entity_id": target_entity_id,
            "relation_type": relation_type,
            "properties": str(properties or {}),
            "source": source,
        }
        return await self._store.store_relation(relation)

    async def retrieve(
        self,
        query: str | None = None,
        subject: str | None = None,
        predicate: str | None = None,
        source: str | None = None,
        limit: int = 20,
    ) -> list[MemoryItem]:
        q = StorageQuery(
            tier=MemoryTier.STRUCTURED,
            content_search=query,
            source=source,
            limit=limit,
        )
        result = await self._store.query(q)
        items = result.items
        if subject:
            items = [i for i in items if isinstance(i.content, dict) and i.content.get("subject") == subject]
        if predicate:
            items = [
                i for i in items
                if isinstance(i.content, dict) and i.content.get("predicate") == predicate
            ]
        return items[:limit]

    async def get(self, item_id: str) -> MemoryItem | None:
        return await self._store.get(item_id)

    async def delete(self, item_id: str) -> bool:
        return await self._store.delete(item_id)

    async def delete_many(self, item_ids: list[str]) -> int:
        return await self._store.delete_many(item_ids)

    async def count(self) -> int:
        return await self._store.count(MemoryTier.STRUCTURED)

    async def stats(self) -> MemoryStats:
        all_stats = await self._store.stats()
        all_stats.items_by_tier = {
            k: v for k, v in all_stats.items_by_tier.items()
            if k == MemoryTier.STRUCTURED.value
        }
        return all_stats

    async def clear(self) -> None:
        await self._store.clear(MemoryTier.STRUCTURED)

    async def compact(self, strategy: Any = None) -> int:
        from memora.compaction.strategies import ImportanceThresholdCompaction
        strat = strategy or ImportanceThresholdCompaction(
            importance_min=self.config.compaction.importance_threshold,
        )
        return await strat.apply(self)

    async def query_facts(
        self,
        subject: str | None = None,
        predicate: str | None = None,
    ) -> list[dict[str, Any]]:
        items = await self.retrieve(subject=subject, predicate=predicate, limit=100)
        return [
            {
                "id": i.id,
                "subject": i.content.get("subject") if isinstance(i.content, dict) else None,
                "predicate": i.content.get("predicate") if isinstance(i.content, dict) else None,
                "object": i.content.get("object") if isinstance(i.content, dict) else None,
                "importance": i.importance,
                "source": i.source,
                "timestamp": i.timestamp,
            }
            for i in items
        ]

    async def close(self) -> None:
        await self._store.close()

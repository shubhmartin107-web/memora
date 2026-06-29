from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import Any

import lancedb
import numpy as np
import pyarrow as pa

from memora.config import LanceDBConfig
from memora.core.memory import MemoryItem, MemoryStats, MemoryTier
from memora.storage.base import StorageBackend, StorageQuery, StorageResult


class LanceDBBackend(StorageBackend):
    def __init__(self, config: LanceDBConfig | None = None):
        from memora.config import LanceDBConfig as _LanceDBConfig
        self.config = config or _LanceDBConfig()
        self._db: lancedb.DBConnection | None = None
        self._table: lancedb.table.Table | None = None
        self._init_lock = asyncio.Lock()

    async def _ensure_connected(self):
        if self._table is not None:
            return
        async with self._init_lock:
            if self._table is not None:
                return
            self._db = await asyncio.to_thread(
                lancedb.connect, self.config.uri
            )
            table_names = await asyncio.to_thread(self._db.table_names)
            if "memory_items" in table_names:
                self._table = await asyncio.to_thread(
                    self._db.open_table, "memory_items"
                )
            else:
                await self._create_table()

    async def _create_table(self):
        schema = pa.schema([
            pa.field("id", pa.utf8()),
            pa.field("tier", pa.utf8()),
            pa.field("content", pa.utf8()),
            pa.field("metadata", pa.utf8()),
            pa.field("timestamp", pa.utf8()),
            pa.field("importance", pa.float32()),
            pa.field("ttl_seconds", pa.int32(), nullable=True),
            pa.field("parent_id", pa.utf8(), nullable=True),
            pa.field("children", pa.utf8()),
            pa.field("source", pa.utf8()),
            pa.field("tags", pa.utf8()),
            pa.field("vector", pa.list_(pa.float32(), self.config.embedding_dim)),
        ])
        self._table = await asyncio.to_thread(
            self._db.create_table,
            "memory_items",
            schema=schema,
            mode="overwrite",
        )

    async def _run(self, fn, *args, **kwargs):
        await self._ensure_connected()
        return await asyncio.to_thread(fn, *args, **kwargs)

    def _make_vector(self, embedding: list[float] | None) -> list[float]:
        if embedding is not None:
            return embedding[: self.config.embedding_dim]
        return [0.0] * self.config.embedding_dim

    def _item_to_record(self, item: MemoryItem) -> dict[str, Any]:
        content = item.content if isinstance(item.content, str) else str(item.content)
        return {
            "id": item.id,
            "tier": item.tier.value,
            "content": content,
            "metadata": str(item.metadata),
            "timestamp": item.timestamp.isoformat(),
            "importance": item.importance,
            "ttl_seconds": int(item.ttl.total_seconds()) if item.ttl is not None else None,
            "parent_id": item.parent_id,
            "children": str(item.children),
            "source": item.source,
            "tags": str(item.tags),
            "vector": self._make_vector(item.embedding),
        }

    def _record_to_item(self, record: dict[str, Any]) -> MemoryItem:
        return MemoryItem(
            id=record["id"],
            tier=MemoryTier(record["tier"]),
            content=record["content"],
            metadata={},
            timestamp=datetime.fromisoformat(record["timestamp"]),
            importance=float(record["importance"]),
            ttl=timedelta(seconds=record["ttl_seconds"]) if record.get("ttl_seconds") else None,
            parent_id=record.get("parent_id"),
            children=[],
            source=record.get("source", "default"),
            tags=[],
            embedding=record.get("vector"),
        )

    # ── StorageBackend interface ───────────────────────────────────────

    async def store(self, item: MemoryItem) -> str:
        await self._ensure_connected()
        record = self._item_to_record(item)
        tbl = self._table

        def _do():
            existing = tbl.search().where(f'id = "{item.id}"').limit(1).to_list()
            if existing:
                tbl.update(where=f'id = "{item.id}"', values=record)
            else:
                tbl.add([record])
            return item.id

        return await self._run(_do)

    async def get(self, item_id: str) -> MemoryItem | None:
        await self._ensure_connected()
        tbl = self._table

        def _do():
            results = tbl.search().where(f'id = "{item_id}"').limit(1).to_list()
            if not results:
                return None
            return self._record_to_item(results[0])

        return await self._run(_do)

    async def delete(self, item_id: str) -> bool:
        await self._ensure_connected()
        tbl = self._table

        def _do():
            existing = tbl.search().where(f'id = "{item_id}"').limit(1).to_list()
            if not existing:
                return False
            tbl.delete(f'id = "{item_id}"')
            return True

        return await self._run(_do)

    async def delete_many(self, item_ids: list[str]) -> int:
        if not item_ids:
            return 0
        await self._ensure_connected()
        tbl = self._table

        def _do():
            count = 0
            for iid in item_ids:
                existing = tbl.search().where(f'id = "{iid}"').limit(1).to_list()
                if existing:
                    tbl.delete(f'id = "{iid}"')
                    count += 1
            return count

        return await self._run(_do)

    async def query(self, q: StorageQuery) -> StorageResult:
        await self._ensure_connected()
        tbl = self._table

        def _do() -> StorageResult:
            filters: list[str] = []
            if q.tier:
                filters.append(f'tier = "{q.tier.value}"')
            if q.source:
                filters.append(f'source = "{q.source}"')
            if q.importance_min is not None:
                filters.append(f"importance >= {q.importance_min}")
            if q.importance_max is not None:
                filters.append(f"importance <= {q.importance_max}")

            if q.embedding is not None:
                query_vec = np.array(q.embedding[: self.config.embedding_dim], dtype=np.float32)
                query = tbl.search(query_vec)
                if filters:
                    query = query.where(" AND ".join(filters))
                results = query.limit(q.top_k).to_list()
            else:
                query = tbl.search()
                if filters:
                    query = query.where(" AND ".join(filters))
                results = query.limit(q.limit).to_list()

            items = [self._record_to_item(r) for r in results]
            return StorageResult(items=items, total=len(items), query=q)

        return await self._run(_do)

    async def count(self, tier: MemoryTier | None = None) -> int:
        await self._ensure_connected()
        tbl = self._table

        def _do() -> int:
            if tier:
                results = tbl.search().where(f'tier = "{tier.value}"').to_list()
            else:
                results = tbl.search().to_list()
            return len(results)

        return await self._run(_do)

    async def list_tiers(self) -> list[MemoryTier]:
        await self._ensure_connected()
        tbl = self._table

        def _do() -> list[MemoryTier]:
            results = tbl.search().to_list()
            seen = set()
            tiers: list[MemoryTier] = []
            for r in results:
                t = r.get("tier")
                if t and t not in seen:
                    seen.add(t)
                    tiers.append(MemoryTier(t))
            return tiers

        return await self._run(_do)

    async def clear(self, tier: MemoryTier | None = None) -> None:
        await self._ensure_connected()
        tbl = self._table

        def _do():
            if tier:
                tbl.delete(f'tier = "{tier.value}"')
            else:
                tbl.delete("id IS NOT NULL")

        await self._run(_do)

    async def stats(self) -> MemoryStats:
        await self._ensure_connected()
        tbl = self._table

        def _do() -> MemoryStats:
            all_items = tbl.search().to_list()
            total = len(all_items)
            items_by_tier: dict[str, int] = {}
            timestamps: list[str] = []
            total_bytes = 0
            for r in all_items:
                t = r.get("tier", "unknown")
                items_by_tier[t] = items_by_tier.get(t, 0) + 1
                ts = r.get("timestamp")
                if ts:
                    timestamps.append(ts)
                content = r.get("content", "")
                total_bytes += len(str(content))

            oldest = min(timestamps) if timestamps else None
            newest = max(timestamps) if timestamps else None

            return MemoryStats(
                total_items=total,
                items_by_tier=items_by_tier,
                oldest_item=datetime.fromisoformat(oldest) if oldest else None,
                newest_item=datetime.fromisoformat(newest) if newest else None,
                total_storage_bytes=total_bytes,
            )

        return await self._run(_do)

    async def close(self) -> None:
        self._db = None
        self._table = None

    async def search_similar(
        self,
        embedding: list[float],
        tier: MemoryTier | None = None,
        top_k: int = 10,
    ) -> list[tuple[MemoryItem, float]]:
        await self._ensure_connected()
        tbl = self._table

        def _do() -> list[tuple[MemoryItem, float]]:
            query_vec = np.array(embedding[: self.config.embedding_dim], dtype=np.float32)
            q = tbl.search(query_vec)
            if tier:
                q = q.where(f'tier = "{tier.value}"')
            results = q.limit(top_k).to_list()
            return [
                (self._record_to_item(r), float(r.get("_distance", 0)))
                for r in results
            ]

        return await self._run(_do)

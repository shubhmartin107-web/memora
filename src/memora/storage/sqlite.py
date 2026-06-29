from __future__ import annotations

import asyncio
import json
import sqlite3
import struct
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

from memora.config import SQLiteConfig
from memora.core.memory import MemoryItem, MemoryStats, MemoryTier
from memora.storage.base import StorageBackend, StorageQuery, StorageResult


class SQLiteBackend(StorageBackend):
    SCHEMA = """
    CREATE TABLE IF NOT EXISTS memory_items (
        id TEXT PRIMARY KEY,
        tier TEXT NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL DEFAULT '{}',
        timestamp TEXT NOT NULL,
        importance REAL NOT NULL DEFAULT 0.5 CHECK(importance >= 0 AND importance <= 1),
        ttl_seconds INTEGER,
        parent_id TEXT,
        children TEXT NOT NULL DEFAULT '[]',
        source TEXT NOT NULL DEFAULT 'default',
        tags TEXT NOT NULL DEFAULT '[]',
        embedding BLOB,
        created_at TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE INDEX IF NOT EXISTS idx_tier ON memory_items(tier);
    CREATE INDEX IF NOT EXISTS idx_source ON memory_items(source);
    CREATE INDEX IF NOT EXISTS idx_timestamp ON memory_items(timestamp);
    CREATE INDEX IF NOT EXISTS idx_importance ON memory_items(importance);
    CREATE INDEX IF NOT EXISTS idx_parent ON memory_items(parent_id);

    CREATE VIRTUAL TABLE IF NOT EXISTS memory_items_fts USING fts5(
        content, tags, source,
        content='memory_items',
        content_rowid='rowid',
        tokenize='porter unicode61'
    );

    CREATE TRIGGER IF NOT EXISTS memory_items_ai AFTER INSERT ON memory_items BEGIN
        INSERT INTO memory_items_fts(rowid, content, tags, source)
        VALUES (new.rowid, new.content, new.tags, new.source);
    END;

    CREATE TRIGGER IF NOT EXISTS memory_items_ad AFTER DELETE ON memory_items BEGIN
        INSERT INTO memory_items_fts(memory_items_fts, rowid, content, tags, source)
        VALUES('delete', old.rowid, old.content, old.tags, old.source);
    END;

    CREATE TRIGGER IF NOT EXISTS memory_items_au AFTER UPDATE ON memory_items BEGIN
        INSERT INTO memory_items_fts(memory_items_fts, rowid, content, tags, source)
        VALUES('delete', old.rowid, old.content, old.tags, old.source);
        INSERT INTO memory_items_fts(rowid, content, tags, source)
        VALUES (new.rowid, new.content, new.tags, new.source);
    END;

    CREATE TABLE IF NOT EXISTS entities (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        type TEXT NOT NULL,
        properties TEXT NOT NULL DEFAULT '{}',
        source TEXT NOT NULL DEFAULT 'default',
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        updated_at TEXT NOT NULL DEFAULT (datetime('now'))
    );

    CREATE TABLE IF NOT EXISTS relations (
        id TEXT PRIMARY KEY,
        source_entity_id TEXT NOT NULL,
        target_entity_id TEXT NOT NULL,
        relation_type TEXT NOT NULL,
        properties TEXT NOT NULL DEFAULT '{}',
        source TEXT NOT NULL DEFAULT 'default',
        created_at TEXT NOT NULL DEFAULT (datetime('now'))
    );
    """

    def __init__(self, config: SQLiteConfig | None = None):
        from memora.config import SQLiteConfig as _SQLiteConfig
        self.config = config or _SQLiteConfig()
        self._conn: sqlite3.Connection | None = None
        self._init_lock = asyncio.Lock()
        self._executor: threading.Thread | None = None

    async def _ensure_connected(self):
        if self._conn is not None:
            return
        async with self._init_lock:
            if self._conn is not None:
                return
            db_path = Path(self.config.db_path)
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            if self.config.wal_mode:
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute(f"PRAGMA cache_size=-{self.config.cache_size_mb * 1024}")
            self._conn.executescript(self.SCHEMA)
            self._conn.commit()

    async def _run(self, fn: Callable, *args: Any, **kwargs: Any) -> Any:
        await self._ensure_connected()
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, lambda: fn(self._conn, *args, **kwargs))

    # ── serialization helpers ──────────────────────────────────────────

    @staticmethod
    def _pack_embedding(emb: list[float] | None) -> bytes | None:
        if emb is None:
            return None
        return struct.pack(f"{len(emb)}d", *emb)

    @staticmethod
    def _unpack_embedding(data: bytes | None) -> list[float] | None:
        if data is None:
            return None
        n = len(data) // 8
        return list(struct.unpack(f"{n}d", data))

    def _item_to_row(self, item: MemoryItem) -> dict[str, Any]:
        content = item.content if isinstance(item.content, str) else json.dumps(item.content)
        return {
            "id": item.id,
            "tier": item.tier.value,
            "content": content,
            "metadata": json.dumps(item.metadata),
            "timestamp": item.timestamp.isoformat(),
            "importance": item.importance,
            "ttl_seconds": int(item.ttl.total_seconds()) if item.ttl is not None else None,
            "parent_id": item.parent_id,
            "children": json.dumps(item.children),
            "source": item.source,
            "tags": json.dumps(item.tags),
            "embedding": self._pack_embedding(item.embedding),
        }

    def _row_to_item(self, row: sqlite3.Row) -> MemoryItem:
        content_raw = row["content"]
        try:
            content = json.loads(content_raw)
        except (json.JSONDecodeError, TypeError):
            content = content_raw
        return MemoryItem(
            id=row["id"],
            tier=MemoryTier(row["tier"]),
            content=content,
            metadata=json.loads(row["metadata"]),
            timestamp=datetime.fromisoformat(row["timestamp"]),
            importance=row["importance"],
            ttl=timedelta(seconds=row["ttl_seconds"]) if row["ttl_seconds"] is not None else None,
            parent_id=row["parent_id"],
            children=json.loads(row["children"]),
            source=row["source"],
            tags=json.loads(row["tags"]),
            embedding=self._unpack_embedding(row["embedding"]),
        )

    # ── StorageBackend interface ───────────────────────────────────────

    async def store(self, item: MemoryItem) -> str:
        row = self._item_to_row(item)

        def _do(conn: sqlite3.Connection) -> str:
            conn.execute(
                """INSERT OR REPLACE INTO memory_items
                   (id, tier, content, metadata, timestamp, importance, ttl_seconds,
                    parent_id, children, source, tags, embedding)
                   VALUES (:id, :tier, :content, :metadata, :timestamp, :importance,
                    :ttl_seconds, :parent_id, :children, :source, :tags, :embedding)""",
                row,
            )
            conn.commit()
            return item.id

        return await self._run(_do)

    async def get(self, item_id: str) -> MemoryItem | None:
        def _do(conn: sqlite3.Connection) -> MemoryItem | None:
            cur = conn.execute("SELECT * FROM memory_items WHERE id = ?", (item_id,))
            row = cur.fetchone()
            return self._row_to_item(row) if row else None

        return await self._run(_do)

    async def delete(self, item_id: str) -> bool:
        def _do(conn: sqlite3.Connection) -> bool:
            cur = conn.execute("DELETE FROM memory_items WHERE id = ?", (item_id,))
            conn.commit()
            return cur.rowcount > 0

        return await self._run(_do)

    async def delete_many(self, item_ids: list[str]) -> int:
        if not item_ids:
            return 0

        def _do(conn: sqlite3.Connection) -> int:
            placeholders = ",".join("?" * len(item_ids))
            cur = conn.execute(
                f"DELETE FROM memory_items WHERE id IN ({placeholders})",
                item_ids,
            )
            conn.commit()
            return cur.rowcount

        return await self._run(_do)

    async def query(self, q: StorageQuery) -> StorageResult:
        def _do(conn: sqlite3.Connection) -> StorageResult:
            conditions: list[str] = []
            params: list[Any] = []

            if q.tier:
                conditions.append("tier = ?")
                params.append(q.tier.value)
            if q.source:
                conditions.append("source = ?")
                params.append(q.source)
            if q.tags:
                tag_parts = " OR ".join("tags LIKE ?" for _ in q.tags)
                conditions.append(f"({tag_parts})")
                params.extend(f'%"{t}"%' for t in q.tags)
            if q.importance_min is not None:
                conditions.append("importance >= ?")
                params.append(q.importance_min)
            if q.importance_max is not None:
                conditions.append("importance <= ?")
                params.append(q.importance_max)
            if q.time_start:
                conditions.append("timestamp >= ?")
                params.append(q.time_start.isoformat())
            if q.time_end:
                conditions.append("timestamp <= ?")
                params.append(q.time_end.isoformat())

            if q.content_search and q.content_search.strip():
                fts_terms = " OR ".join(
                    f'"{w}"' for w in q.content_search.strip().split() if w
                )
                if fts_terms:
                    fts_cur = conn.execute(
                        "SELECT rowid FROM memory_items_fts WHERE memory_items_fts MATCH ?",
                        (fts_terms,),
                    )
                    fts_rowids = [r["rowid"] for r in fts_cur.fetchall()]
                    if fts_rowids:
                        placeholders = ",".join("?" * len(fts_rowids))
                        conditions.append(f"rowid IN ({placeholders})")
                        params.extend(fts_rowids)
                    else:
                        return StorageResult(items=[], total=0, query=q)

            where = " AND ".join(conditions) if conditions else "1=1"

            count_cur = conn.execute(
                f"SELECT COUNT(*) as cnt FROM memory_items WHERE {where}", params
            )
            total: int = count_cur.fetchone()["cnt"]

            rows = conn.execute(
                f"SELECT * FROM memory_items WHERE {where} ORDER BY timestamp DESC LIMIT ? OFFSET ?",
                [*params, q.limit, q.offset],
            ).fetchall()

            items = [self._row_to_item(r) for r in rows]
            return StorageResult(items=items, total=total, query=q)

        return await self._run(_do)

    async def count(self, tier: MemoryTier | None = None) -> int:
        def _do(conn: sqlite3.Connection) -> int:
            if tier:
                cur = conn.execute(
                    "SELECT COUNT(*) as cnt FROM memory_items WHERE tier = ?",
                    (tier.value,),
                )
            else:
                cur = conn.execute("SELECT COUNT(*) as cnt FROM memory_items")
            return cur.fetchone()["cnt"]

        return await self._run(_do)

    async def list_tiers(self) -> list[MemoryTier]:
        def _do(conn: sqlite3.Connection) -> list[MemoryTier]:
            cur = conn.execute("SELECT DISTINCT tier FROM memory_items")
            return [MemoryTier(r["tier"]) for r in cur.fetchall()]

        return await self._run(_do)

    async def clear(self, tier: MemoryTier | None = None) -> None:
        def _do(conn: sqlite3.Connection) -> None:
            if tier:
                conn.execute("DELETE FROM memory_items WHERE tier = ?", (tier.value,))
            else:
                conn.execute("DELETE FROM memory_items")
            conn.commit()

        return await self._run(_do)

    async def stats(self) -> MemoryStats:
        def _do(conn: sqlite3.Connection) -> MemoryStats:
            total = conn.execute("SELECT COUNT(*) as cnt FROM memory_items").fetchone()["cnt"]
            tier_rows = conn.execute(
                "SELECT tier, COUNT(*) as cnt FROM memory_items GROUP BY tier"
            ).fetchall()
            items_by_tier = {r["tier"]: r["cnt"] for r in tier_rows}

            time_row = conn.execute(
                "SELECT MIN(timestamp) as oldest, MAX(timestamp) as newest FROM memory_items"
            ).fetchone()
            oldest = datetime.fromisoformat(time_row["oldest"]) if time_row and time_row["oldest"] else None
            newest = datetime.fromisoformat(time_row["newest"]) if time_row and time_row["newest"] else None

            size_row = conn.execute(
                "SELECT SUM(LENGTH(content) + LENGTH(metadata) + LENGTH(tags)) "
                "as total_bytes FROM memory_items"
            ).fetchone()
            total_bytes = size_row["total_bytes"] if size_row and size_row["total_bytes"] else 0

            return MemoryStats(
                total_items=total,
                items_by_tier=items_by_tier,
                oldest_item=oldest,
                newest_item=newest,
                total_storage_bytes=total_bytes,
            )

        return await self._run(_do)

    async def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── entity / relation helpers ──────────────────────────────────────

    async def store_entity(self, entity: dict[str, Any]) -> str:
        def _do(conn: sqlite3.Connection) -> str:
            conn.execute(
                """INSERT OR REPLACE INTO entities
                   (id, name, type, properties, source)
                   VALUES (:id, :name, :type, :properties, :source)""",
                entity,
            )
            conn.commit()
            return entity["id"]

        return await self._run(_do)

    async def store_relation(self, relation: dict[str, Any]) -> str:
        def _do(conn: sqlite3.Connection) -> str:
            conn.execute(
                "INSERT OR REPLACE INTO relations "
                "(id, source_entity_id, target_entity_id, relation_type, properties, source) "
                "VALUES (:id, :source_entity_id, :target_entity_id, :relation_type, :properties, :source)",
                relation,
            )
            conn.commit()
            return relation["id"]

        return await self._run(_do)

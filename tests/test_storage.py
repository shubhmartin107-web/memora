
import pytest

from memora.config import MemoraConfig
from memora.core.memory import MemoryItem, MemoryTier
from memora.storage.base import StorageQuery


@pytest.fixture
def cfg(tmp_path):
    c = MemoraConfig()
    c.sqlite.db_path = str(tmp_path / "test.db")
    c.lancedb.uri = str(tmp_path / "lancedb")
    return c


class TestSQLiteBackend:
    @pytest.fixture
    async def store(self, cfg):
        from memora.storage.sqlite import SQLiteBackend
        s = SQLiteBackend(cfg.sqlite)
        yield s
        await s.close()

    async def test_store_and_get(self, store):
        item = MemoryItem(
            tier=MemoryTier.WORKING,
            content="test item",
            importance=0.8,
            tags=["test"],
        )
        item_id = await store.store(item)
        assert item_id == item.id

        retrieved = await store.get(item_id)
        assert retrieved is not None
        assert retrieved.content == "test item"
        assert retrieved.importance == 0.8

    async def test_store_and_get_nonexistent(self, store):
        result = await store.get("nonexistent")
        assert result is None

    async def test_delete(self, store):
        item = MemoryItem(tier=MemoryTier.WORKING, content="delete me")
        item_id = await store.store(item)
        assert await store.delete(item_id) is True
        assert await store.get(item_id) is None

    async def test_delete_nonexistent(self, store):
        assert await store.delete("nonexistent") is False

    async def test_count(self, store):
        assert await store.count() == 0
        await store.store(MemoryItem(tier=MemoryTier.WORKING, content="a"))
        await store.store(MemoryItem(tier=MemoryTier.EPISODIC, content="b"))
        assert await store.count() == 2
        assert await store.count(MemoryTier.WORKING) == 1

    async def test_query_by_tier(self, store):
        await store.store(MemoryItem(tier=MemoryTier.WORKING, content="w1"))
        await store.store(MemoryItem(tier=MemoryTier.EPISODIC, content="e1"))
        q = StorageQuery(tier=MemoryTier.WORKING)
        result = await store.query(q)
        assert len(result.items) == 1
        assert result.items[0].content == "w1"

    async def test_query_content_search(self, store):
        await store.store(MemoryItem(tier=MemoryTier.WORKING, content="python is great"))
        await store.store(MemoryItem(tier=MemoryTier.WORKING, content="javascript is okay"))
        q = StorageQuery(content_search="python")
        result = await store.query(q)
        assert len(result.items) == 1

    async def test_clear(self, store):
        await store.store(MemoryItem(tier=MemoryTier.WORKING, content="x"))
        await store.clear(MemoryTier.WORKING)
        assert await store.count() == 0

    async def test_stats(self, store):
        await store.store(MemoryItem(tier=MemoryTier.WORKING, content="a", importance=0.5))
        await store.store(MemoryItem(tier=MemoryTier.WORKING, content="b", importance=0.9))
        stats = await store.stats()
        assert stats.total_items == 2
        assert "working" in stats.items_by_tier

    async def test_entity_relation(self, store):
        eid = await store.store_entity({
            "id": "e1", "name": "Python", "type": "language", "properties": "{}", "source": "test",
        })
        assert eid == "e1"
        rid = await store.store_relation({
            "id": "r1", "source_entity_id": "e1", "target_entity_id": "e2",
            "relation_type": "influences", "properties": "{}", "source": "test",
        })
        assert rid == "r1"

    async def test_delete_many(self, store):
        ids = []
        for i in range(5):
            item = MemoryItem(tier=MemoryTier.WORKING, content=f"item_{i}")
            ids.append(await store.store(item))
        count = await store.delete_many(ids[2:])
        assert count == 3
        assert await store.count() == 2


class TestLanceDBBackend:
    @pytest.fixture
    async def store(self, cfg):
        from memora.storage.vectordb import LanceDBBackend
        s = LanceDBBackend(cfg.lancedb)
        yield s
        await s.close()

    async def test_store_and_get(self, store):
        item = MemoryItem(
            tier=MemoryTier.SEMANTIC,
            content="vector content",
            importance=0.7,
            embedding=[0.1] * 768,
        )
        item_id = await store.store(item)
        retrieved = await store.get(item_id)
        assert retrieved is not None
        assert retrieved.content == "vector content"

    async def test_vector_search(self, store):
        await store.store(MemoryItem(
            tier=MemoryTier.SEMANTIC, content="python language",
            embedding=[0.01 * i for i in range(768)],
        ))
        q = StorageQuery(
            tier=MemoryTier.SEMANTIC,
            embedding=[0.01 * i for i in range(768)],
            top_k=5,
        )
        result = await store.query(q)
        assert len(result.items) == 1

    async def test_search_similar(self, store):
        await store.store(MemoryItem(
            tier=MemoryTier.SEMANTIC, content="test embedding",
            embedding=[0.05] * 768,
        ))
        results = await store.search_similar([0.05] * 768, top_k=5)
        assert len(results) >= 1
        assert isinstance(results[0], tuple)
        assert len(results[0]) == 2

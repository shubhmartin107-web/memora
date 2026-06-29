import pytest

from memora import MemoraConfig


@pytest.fixture
def cfg(tmp_path):
    c = MemoraConfig()
    c.sqlite.db_path = str(tmp_path / "test.db")
    c.lancedb.uri = str(tmp_path / "lancedb")
    return c


class TestWorkingMemory:
    @pytest.fixture
    async def mem(self, cfg):
        from memora.core.working import WorkingMemory
        m = WorkingMemory(cfg)
        yield m
        await m.close()

    async def test_store_retrieve(self, mem):
        await mem.store("test content", importance=0.8, tags=["test"])
        items = await mem.retrieve(limit=10)
        assert len(items) == 1
        assert items[0].content == "test content"

    async def test_auto_expire(self, mem):
        from datetime import timedelta

        from memora.core.memory import MemoryItem, MemoryTier
        item = MemoryItem(
            tier=MemoryTier.WORKING,
            content="expired",
            ttl=timedelta(seconds=0),
            timestamp=__import__('datetime').datetime.utcnow() - timedelta(hours=1),
        )
        await mem._store.store(item)
        assert await mem.count() == 1
        await mem._auto_expire()
        assert await mem.count() == 0


class TestEpisodicMemory:
    @pytest.fixture
    async def mem(self, cfg):
        from memora.core.episodic import EpisodicMemory
        m = EpisodicMemory(cfg)
        yield m
        await m.close()

    async def test_store_retrieve(self, mem):
        await mem.store_episode("episode content", importance=0.7)
        items = await mem.retrieve(limit=10)
        assert len(items) == 1


class TestSemanticMemory:
    @pytest.fixture
    async def mem(self, cfg):
        from memora.core.semantic import SemanticMemory
        m = SemanticMemory(cfg)
        yield m
        await m.close()

    async def test_store_concept(self, mem):
        await mem.store_concept(
            "test concept", embedding=[0.01 * i for i in range(768)], importance=0.6,
        )
        items = await mem.retrieve(embedding=[0.01 * i for i in range(768)])
        assert len(items) == 1


class TestStructuredMemory:
    @pytest.fixture
    async def mem(self, cfg):
        from memora.core.structured import StructuredMemory
        m = StructuredMemory(cfg)
        yield m
        await m.close()

    async def test_facts(self, mem):
        await mem.store_fact(subject="Python", predicate="is_a", obj="language", importance=0.9)
        facts = await mem.query_facts(subject="Python")
        assert len(facts) == 1
        assert facts[0]["object"] == "language"

    async def test_entity_relation(self, mem):
        eid = await mem.store_entity("Python", "language", source="test")
        eid2 = await mem.store_entity("JavaScript", "language", source="test")
        await mem.store_relation(eid, eid2, "competitor", source="test")

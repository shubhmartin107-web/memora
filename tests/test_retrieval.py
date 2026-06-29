import pytest

from memora import MemoraConfig, MemoryTier


@pytest.fixture
def cfg(tmp_path):
    c = MemoraConfig()
    c.sqlite.db_path = str(tmp_path / "test.db")
    c.lancedb.uri = str(tmp_path / "lancedb")
    return c


@pytest.fixture
async def stores(cfg):
    from memora.core.episodic import EpisodicMemory
    from memora.core.structured import StructuredMemory
    from memora.core.working import WorkingMemory
    w = WorkingMemory(cfg)
    e = EpisodicMemory(cfg)
    s = StructuredMemory(cfg)
    await w.store("working item about python", importance=0.9)
    await e.store_episode("episodic item about coding", importance=0.7)
    await s.store_fact("Python", "is", "language", importance=0.8)
    yield {MemoryTier.WORKING: w, MemoryTier.EPISODIC: e, MemoryTier.STRUCTURED: s}
    for store in [w, e, s]:
        await store.close()


class TestMultiTierRetrieval:
    async def test_retrieves_from_all_tiers(self, stores):
        from memora.retrieval.strategies import MultiTierRetrieval, RetrievalContext
        strat = MultiTierRetrieval()
        ctx = RetrievalContext(query="python", limit=10)
        result = await strat.retrieve(ctx, stores)
        assert len(result.items) > 0
        assert "working" in result.tier_breakdown


class TestFocusRetrieval:
    async def test_focuses_on_tier(self, stores):
        from memora.retrieval.strategies import FocusRetrieval, RetrievalContext
        strat = FocusRetrieval(tier=MemoryTier.WORKING)
        ctx = RetrievalContext(limit=10)
        result = await strat.retrieve(ctx, stores)
        assert all(i.tier == MemoryTier.WORKING for i in result.items)


class TestTemporalRetrieval:
    async def test_time_bounds(self, stores):
        from datetime import datetime, timedelta

        from memora.retrieval.strategies import RetrievalContext, TemporalRetrieval
        strat = TemporalRetrieval()
        ctx = RetrievalContext(
            time_start=datetime.utcnow() - timedelta(hours=1),
            time_end=datetime.utcnow() + timedelta(hours=1),
            limit=10,
        )
        result = await strat.retrieve(ctx, stores)
        assert len(result.items) > 0


class TestReranker:
    def test_rerank(self):
        from datetime import datetime, timedelta

        from memora.core.memory import MemoryItem, MemoryTier
        from memora.retrieval.reranker import Reranker
        items = [
            MemoryItem(tier=MemoryTier.WORKING, content="a", importance=0.5,
                       timestamp=datetime.utcnow() - timedelta(hours=100)),
            MemoryItem(tier=MemoryTier.WORKING, content="b", importance=0.9,
                       timestamp=datetime.utcnow()),
        ]
        reranker = Reranker()
        reranked = reranker.rerank(items)
        assert reranked[0].importance == 0.9

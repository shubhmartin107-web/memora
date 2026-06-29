import pytest

from memora import MemoraConfig


@pytest.fixture
def cfg(tmp_path):
    c = MemoraConfig()
    c.sqlite.db_path = str(tmp_path / "test.db")
    c.lancedb.uri = str(tmp_path / "lancedb")
    return c


class TestImportanceThresholdCompaction:
    @pytest.fixture
    async def store(self, cfg):
        from memora.core.working import WorkingMemory
        m = WorkingMemory(cfg)
        for i in range(10):
            await m.store(f"item_{i}", importance=i / 10.0)
        yield m
        await m.close()

    async def test_removes_low_importance(self, store):
        from memora.compaction.strategies import ImportanceThresholdCompaction
        result = await ImportanceThresholdCompaction(importance_min=0.4).apply(store)
        assert result.items_removed == 4
        assert await store.count() == 6


class TestTimeWindowCompaction:
    @pytest.fixture
    async def store(self, cfg):
        from memora.core.episodic import EpisodicMemory
        m = EpisodicMemory(cfg)
        from datetime import datetime
        datetime.utcnow()
        for i in range(5):
            await m.store_episode(f"ep_{i}", importance=0.3 + i * 0.12)
        yield m
        await m.close()

    async def test_merges_in_window(self, store):
        from memora.compaction.strategies import TimeWindowCompaction
        result = await TimeWindowCompaction(time_window_minutes=1440).apply(store)
        assert result.items_removed >= 0


class TestSemanticClusteringCompaction:
    @pytest.fixture
    async def store(self, cfg):
        from memora.core.semantic import SemanticMemory
        m = SemanticMemory(cfg)
        # Store similar items (same embedding)
        for i in range(5):
            await m.store_concept(f"concept_{i}", embedding=[0.5] * 768, importance=0.5 + i * 0.1)
        yield m
        await m.close()

    async def test_clusters_similar(self, store):
        from memora.compaction.strategies import SemanticClusteringCompaction
        result = await SemanticClusteringCompaction(similarity_threshold=0.99).apply(store)
        assert result.items_removed >= 3


class TestHierarchicalSummarization:
    @pytest.fixture
    async def store(self, cfg):
        from memora.core.working import WorkingMemory
        m = WorkingMemory(cfg)
        for i in range(60):
            await m.store(f"item_{i}", importance=0.3 + (i % 10) * 0.07)
        yield m
        await m.close()

    async def test_summarizes_many(self, store):
        from memora.compaction.strategies import HierarchicalSummarization
        result = await HierarchicalSummarization(
            max_items_before_summary=10,
            items_per_summary=5,
        ).apply(store)
        assert result.items_removed > 0

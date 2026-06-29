from datetime import datetime, timedelta

from memora.config import MemoraConfig
from memora.core.memory import MemoryItem, MemoryStats, MemoryTier


class TestMemoryItem:
    def test_create_minimal(self):
        item = MemoryItem(tier=MemoryTier.WORKING, content="hello")
        assert item.id is not None
        assert len(item.id) == 32
        assert item.tier == MemoryTier.WORKING
        assert item.content == "hello"
        assert item.importance == 0.5
        assert item.source == "default"
        assert item.tags == []

    def test_create_full(self):
        item = MemoryItem(
            tier=MemoryTier.SEMANTIC,
            content={"key": "value"},
            importance=0.9,
            ttl=timedelta(hours=1),
            source="test",
            tags=["a", "b"],
            metadata={"env": "prod"},
        )
        assert item.importance == 0.9
        assert item.ttl == timedelta(hours=1)
        assert item.source == "test"

    def test_is_expired(self):
        item = MemoryItem(
            tier=MemoryTier.WORKING,
            content="x",
            ttl=timedelta(seconds=1),
            timestamp=datetime.utcnow() - timedelta(seconds=5),
        )
        assert item.is_expired()

    def test_not_expired(self):
        item = MemoryItem(
            tier=MemoryTier.WORKING,
            content="x",
            ttl=timedelta(hours=1),
        )
        assert not item.is_expired()

    def test_no_ttl(self):
        item = MemoryItem(tier=MemoryTier.SEMANTIC, content="x")
        assert not item.is_expired()

    def test_to_dict_roundtrip(self):
        original = MemoryItem(
            tier=MemoryTier.EPISODIC,
            content="test content",
            importance=0.7,
            tags=["tag1"],
            ttl=timedelta(minutes=30),
        )
        d = original.to_dict()
        restored = MemoryItem.from_dict(d)
        assert restored.id == original.id
        assert restored.tier == original.tier
        assert restored.content == original.content
        assert restored.importance == original.importance
        assert restored.tags == original.tags
        assert restored.ttl == original.ttl


class TestMemoryStats:
    def test_create(self):
        stats = MemoryStats(total_items=5, items_by_tier={"working": 3, "episodic": 2})
        assert stats.total_items == 5
        assert stats.items_by_tier["working"] == 3


class TestMemoraConfig:
    def test_default_config(self):
        cfg = MemoraConfig()
        assert cfg.sqlite.db_path.endswith("memory.db")
        assert cfg.lancedb.embedding_dim == 768
        assert cfg.compaction.working_max_items == 100
        assert cfg.provider.ollama_base_url == "http://localhost:11434"

    def test_data_dir_created(self, tmp_path):
        cfg = MemoraConfig()
        cfg.data_dir = str(tmp_path / ".memora")
        cfg.sqlite.db_path = str(tmp_path / ".memora" / "test.db")
        cfg.lancedb.uri = str(tmp_path / ".memora" / "lancedb")
        cfg.ensure_dirs()
        assert (tmp_path / ".memora").exists()

import pytest

from memora import MemoraConfig, MemoryTier


@pytest.mark.asyncio
async def test_full_memory_lifecycle(tmp_path):
    cfg = MemoraConfig()
    cfg.sqlite.db_path = str(tmp_path / "test.db")
    cfg.lancedb.uri = str(tmp_path / "lancedb")

    from memora.core.episodic import EpisodicMemory
    from memora.core.semantic import SemanticMemory
    from memora.core.structured import StructuredMemory
    from memora.core.working import WorkingMemory
    from memora.retrieval.strategies import MultiTierRetrieval, RetrievalContext

    working = WorkingMemory(cfg)
    episodic = EpisodicMemory(cfg)
    semantic = SemanticMemory(cfg)
    structured = StructuredMemory(cfg)

    w_id = await working.store("Working memory item", importance=0.8)
    e_id = await episodic.store_episode("Episodic memory item", importance=0.7)
    s_id = await semantic.store_concept(
        "Semantic memory concept",
        embedding=[0.01 * i for i in range(768)],
        importance=0.6,
    )
    f_id = await structured.store_fact("subject", "predicate", "object", importance=0.9)

    assert await working.get(w_id) is not None
    assert await episodic.get(e_id) is not None
    assert await semantic.get(s_id) is not None
    assert await structured.get(f_id) is not None

    # Count total items across all tiers
    total = await working.count() + await episodic.count() + await semantic.count() + await structured.count()
    assert total == 4

    # Verify MultiTierRetrieval works (semantic needs embedding in ctx)
    strat = MultiTierRetrieval()
    ctx = RetrievalContext(query="memory", embedding=[0.01 * i for i in range(768)], limit=20)
    stores = {
        MemoryTier.WORKING: working,
        MemoryTier.EPISODIC: episodic,
        MemoryTier.SEMANTIC: semantic,
        MemoryTier.STRUCTURED: structured,
    }
    result = await strat.retrieve(ctx, stores)
    assert result.total_candidates >= 2

    for store in [working, episodic, semantic, structured]:
        await store.close()


@pytest.mark.asyncio
async def test_agent_with_compaction(tmp_path):
    cfg = MemoraConfig()
    cfg.sqlite.db_path = str(tmp_path / "test.db")
    cfg.lancedb.uri = str(tmp_path / "lancedb")

    from memora.agent.base import MemoraAgent
    from memora.compaction.strategies import ImportanceThresholdCompaction

    agent = MemoraAgent(config=cfg, source="compact_test")
    for i in range(20):
        await agent.observe(f"observation_{i}", importance=0.1 + i * 0.04)

    wm = agent.working
    assert await wm.count() == 20

    await ImportanceThresholdCompaction(importance_min=0.4).apply(wm)
    assert await wm.count() < 20

    await agent.close()

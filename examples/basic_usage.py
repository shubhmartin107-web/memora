"""Basic Memora usage example.

Run: python examples/basic_usage.py
"""

import asyncio
import tempfile
import os

from memora import MemoraConfig


async def main():
    cfg = MemoraConfig()
    cfg.data_dir = os.path.join(tempfile.gettempdir(), "memora_demo")
    cfg.sqlite.db_path = os.path.join(cfg.data_dir, "memory.db")
    cfg.lancedb.uri = os.path.join(cfg.data_dir, "lancedb")

    from memora.core.working import WorkingMemory
    from memora.core.episodic import EpisodicMemory
    from memora.core.semantic import SemanticMemory
    from memora.core.structured import StructuredMemory

    working = WorkingMemory(cfg)
    episodic = EpisodicMemory(cfg)
    semantic = SemanticMemory(cfg)
    structured = StructuredMemory(cfg)

    # Store in working memory
    w_id = await working.store(
        "User prefers concise Python examples.",
        importance=0.9,
        tags=["preference", "python"],
    )
    print(f"Stored working memory item: {w_id[:8]}")

    # Store an episode
    e_id = await episodic.store_episode(
        "User asked about async/await patterns.\nExplained coroutines and tasks.",
        importance=0.7,
        tags=["python", "async"],
    )
    print(f"Stored episode: {e_id[:8]}")

    # Store a semantic concept (requires embedding)
    s_id = await semantic.store_concept(
        "Python async/await enables concurrent code",
        embedding=[0.01 * i for i in range(768)],
        importance=0.6,
        tags=["python", "async"],
    )
    print(f"Stored semantic concept: {s_id[:8]}")

    # Store a structured fact
    f_id = await structured.store_fact(
        subject="user",
        predicate="prefers",
        obj="concise Python examples",
        importance=0.95,
    )
    print(f"Stored fact: {f_id[:8]}")

    # Retrieve from working memory
    items = await working.retrieve(query="python", limit=5)
    print(f"\nWorking memory search 'python': {len(items)} results")
    for item in items:
        print(f"  [{item.tier.value}|{item.importance:.1f}] {item.content[:60]}")

    # Query structured facts
    facts = await structured.query_facts(subject="user")
    print(f"\nFacts about 'user': {len(facts)}")
    for fact in facts:
        print(f"  {fact['subject']} {fact['predicate']} {fact['object']}")

    # Get stats
    for name, store in [("working", working), ("episodic", episodic), ("structured", structured)]:
        stats = await store.stats()
        print(f"\n{name.title()} stats: {stats.total_items} items")

    for store in [working, episodic, semantic, structured]:
        await store.close()

    print("\nMemora basic usage complete!")


if __name__ == "__main__":
    asyncio.run(main())

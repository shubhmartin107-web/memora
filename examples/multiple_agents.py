"""Multiple agents with isolated memory.

Run: python examples/multiple_agents.py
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

    from memora.agent.base import MemoraAgent

    alice = MemoraAgent(config=cfg, source="alice")
    bob = MemoraAgent(config=cfg, source="bob")

    # Alice stores facts
    await alice.observe("Alice likes hiking", importance=0.9)
    await alice.observe("Alice's favorite color is blue", importance=0.7)

    # Bob stores different facts
    await bob.observe("Bob enjoys cooking", importance=0.9)
    await bob.observe("Bob's favorite food is pizza", importance=0.8)

    # Alice's context should only show Alice's info
    alice_ctx = await alice.get_context(limit=10)
    print(f"=== Alice's Memory ===\n{alice_ctx}\n")

    # Bob's context should only show Bob's info
    bob_ctx = await bob.get_context(limit=10)
    print(f"=== Bob's Memory ===\n{bob_ctx}\n")

    # Verify isolation
    assert "Bob" not in alice_ctx, "Alice should not see Bob's memories!"
    assert "Alice" not in bob_ctx, "Bob should not see Alice's memories!"
    print("Memory isolation verified - each agent only sees their own data.")

    await alice.close()
    await bob.close()
    print("\nMulti-agent demo complete!")


if __name__ == "__main__":
    asyncio.run(main())

"""Memora agent integration example.

Run: python examples/agent_integration.py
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

    agent = MemoraAgent(config=cfg, source="demo_agent")

    print("=== Agent Memory Demo ===\n")

    await agent.observe("User's name is Alice", importance=0.9)
    await agent.observe("Alice prefers short responses", importance=0.8)
    await agent.think("I should remember Alice's preferences")
    await agent.act("send_message", "Hello Alice!", importance=0.5)

    await agent.store_fact("Alice", "prefers", "short responses", importance=0.9)

    # Remember context
    context = await agent.get_context(query="Alice", limit=10)
    print(f"Context for 'Alice':\n{context}\n")

    await agent.episode_complete()
    print("Episode consolidated!\n")

    # Full conversation in a second session
    context = await agent.get_context(limit=20)
    print(f"All remembered context:\n{context}\n")

    await agent.close()
    print("Agent memory demo complete!")


if __name__ == "__main__":
    asyncio.run(main())

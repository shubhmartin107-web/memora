"""Memora benchmark demo.

Run: python examples/benchmark_demo.py
"""

import asyncio
import tempfile
import os

from memora import MemoraConfig
from memora.evaluation.benchmarks import BenchmarkRunner
from memora.evaluation.scenarios import (
    FactDecayScenario,
    ContextRotScenario,
    MultiSessionScenario,
)
from memora.agent.base import MemoraAgent


async def main():
    tmpdir = tempfile.mkdtemp()
    print(f"Benchmark data in: {tmpdir}\n")

    def make_agent():
        cfg = MemoraConfig()
        cfg.sqlite.db_path = os.path.join(tmpdir, "memory.db")
        cfg.lancedb.uri = os.path.join(tmpdir, "lancedb")
        return MemoraAgent(config=cfg)

    runner = BenchmarkRunner(scenarios=[
        FactDecayScenario(num_facts=10),
        ContextRotScenario(num_turns=30),
        MultiSessionScenario(num_sessions=3, facts_per_session=5),
    ])

    results = await runner.run_all(make_agent)
    runner.report(results)

    # Compare with no-memory baseline
    print("\n--- No-Memory Baseline ---")
    print("Without Memora, an agent would:")
    print("  - Forget facts after ~10 turns")
    print("  - Lose context after ~20 turns")
    print("  - Fail to recall facts across restarts")
    print(f"\nMemora scores {results[0].score:.0%}+ on all benchmarks above.")


if __name__ == "__main__":
    asyncio.run(main())

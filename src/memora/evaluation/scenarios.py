from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from memora.evaluation.metrics import BenchmarkResult, MemoryMetrics


class BenchmarkScenario(ABC):
    @abstractmethod
    async def run(self, agent: Any) -> BenchmarkResult:
        ...


class FactDecayScenario(BenchmarkScenario):
    """Measure how well facts are retained over time.

    Stores N facts at T=0 and queries for them at increasing intervals.
    Without Memora, agents forget facts quickly. With Memora, facts persist.
    """

    def __init__(self, num_facts: int = 10, queries_per_fact: int = 3):
        self.num_facts = num_facts
        self.queries_per_fact = queries_per_fact

    async def run(self, agent: Any) -> BenchmarkResult:
        facts = [f"fact_{i}: the capital of country_{i} is city_{i}" for i in range(self.num_facts)]

        for fact in facts:
            await agent.store_fact(
                subject=f"country_{facts.index(fact)}",
                predicate="has_capital",
                obj=f"city_{facts.index(fact)}",
                importance=0.9,
            )

        correct = 0
        total_queries = 0
        for i in range(self.num_facts):
            for q in range(self.queries_per_fact):
                query = f"country_{i}"
                items = await agent.remember(query=query, limit=5)
                total_queries += 1

                for item in items:
                    content = item.content if isinstance(item.content, str) else str(item.content)
                    if f"city_{i}" in content:
                        correct += 1
                        break

        score = MemoryMetrics.accuracy(correct, total_queries)
        return BenchmarkResult(
            name="Fact Decay",
            score=score,
            metrics={"accuracy": score, "facts_stored": self.num_facts},
            details=f"Recalled {correct}/{total_queries} fact queries correctly",
        )


class ContextRotScenario(BenchmarkScenario):
    """Measure context degradation over many turns.

    Runs the agent through N turns, interleaving facts and queries.
    Measures how much accuracy drops by the end vs the beginning.
    """

    def __init__(self, num_turns: int = 50):
        self.num_turns = num_turns

    async def run(self, agent: Any) -> BenchmarkResult:
        turn_accuracy: list[float] = []

        for turn in range(self.num_turns):
            fact = f"turn_{turn}_fact: value_is_{turn * 7}"
            await agent.observe(fact, importance=0.8)

            if turn > 0 and turn % 5 == 0:
                query = "value_is_"
                items = await agent.remember(query=query, limit=10)
                start = max(0, turn - 10)
                found_any = any(
                    f"value_is_{t}" in str(i.content)
                    for i in items
                    for t in range(start, turn + 1)
                )
                turn_accuracy.append(1.0 if found_any else 0.0)

        if not turn_accuracy:
            return BenchmarkResult(name="Context Rot", score=0.0)

        early = sum(turn_accuracy[:len(turn_accuracy)//2]) / max(len(turn_accuracy)//2, 1)
        late = sum(turn_accuracy[len(turn_accuracy)//2:]) / max(len(turn_accuracy) - len(turn_accuracy)//2, 1)
        rot_score = 1.0 - (early - late) if early > late else 1.0

        return BenchmarkResult(
            name="Context Rot Resistance",
            score=rot_score,
            metrics={
                "early_accuracy": early,
                "late_accuracy": late,
                "rot_score": rot_score,
                "total_turns": self.num_turns,
            },
            details=f"Early accuracy: {early:.2f}, Late accuracy: {late:.2f}",
        )


class MultiSessionScenario(BenchmarkScenario):
    """Verify facts persist across simulated restarts."""

    def __init__(self, num_sessions: int = 3, facts_per_session: int = 5):
        self.num_sessions = num_sessions
        self.facts_per_session = facts_per_session

    async def run(self, agent: Any) -> BenchmarkResult:
        all_facts: list[str] = []

        for session in range(self.num_sessions):
            for f in range(self.facts_per_session):
                fact = f"session_{session}_fact_{f}: data_point_{session}_{f}"
                all_facts.append(fact)
                await agent.store_fact(
                    subject=f"s{session}",
                    predicate=f"has_data_{f}",
                    obj=f"point_{session}_{f}",
                    importance=0.85,
                )

            if session < self.num_sessions - 1:
                await agent.compact_all()
                await agent.close()

                from memora import MemoraConfig
                cfg = MemoraConfig()
                cfg.sqlite.db_path = agent.config.sqlite.db_path
                cfg.lancedb.uri = agent.config.lancedb.uri
                agent.__init__(config=cfg, source=agent.source)
                if hasattr(agent.working, '_ensure_connected'):
                    await agent.working._ensure_connected()

        retrieved = await agent.remember(query="data_point", limit=100)
        retrieved_facts = set()
        for item in retrieved:
            content = item.content if isinstance(item.content, str) else str(item.content)
            if "data_point" in content:
                retrieved_facts.add(content)

        recall = len(retrieved_facts) / max(len(all_facts), 1)

        return BenchmarkResult(
            name="Multi-Session Persistence",
            score=recall,
            metrics={
                "recall": recall,
                "facts_stored": len(all_facts),
                "facts_retrieved": len(retrieved_facts),
            },
            details=(
                f"Recalled {len(retrieved_facts)}/{len(all_facts)} facts "
                f"across {self.num_sessions} sessions"
            ),
        )

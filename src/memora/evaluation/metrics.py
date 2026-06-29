from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class BenchmarkResult:
    name: str
    score: float = 0.0
    metrics: dict[str, float] = field(default_factory=dict)
    details: str = ""


class MemoryMetrics:
    @staticmethod
    def precision(relevant: int, retrieved: int) -> float:
        if retrieved == 0:
            return 0.0
        return relevant / retrieved

    @staticmethod
    def recall(relevant_retrieved: int, total_relevant: int) -> float:
        if total_relevant == 0:
            return 1.0
        return relevant_retrieved / total_relevant

    @staticmethod
    def f1_score(precision: float, recall: float) -> float:
        if precision + recall == 0:
            return 0.0
        return 2 * precision * recall / (precision + recall)

    @staticmethod
    def information_preservation(
        original_facts: set[str],
        retrieved_facts: set[str],
    ) -> float:
        if not original_facts:
            return 1.0
        preserved = original_facts & retrieved_facts
        return len(preserved) / len(original_facts)

    @staticmethod
    def accuracy(correct: int, total: int) -> float:
        if total == 0:
            return 0.0
        return correct / total

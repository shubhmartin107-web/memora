from __future__ import annotations

from datetime import datetime

from memora.core.memory import MemoryItem, MemoryTier


class Reranker:
    def rerank(
        self,
        items: list[MemoryItem],
        query: str | None = None,
        weights: dict[MemoryTier, float] | None = None,
    ) -> list[MemoryItem]:
        if not items:
            return []

        now = datetime.utcnow()
        weights = weights or {}
        scored: list[tuple[float, MemoryItem]] = []

        for item in items:
            score = self._compute_score(item, now, weights)
            scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored]

    def _compute_score(
        self,
        item: MemoryItem,
        now: datetime,
        weights: dict[MemoryTier, float],
    ) -> float:
        importance = item.importance

        hours_ago = (now - item.timestamp).total_seconds() / 3600
        recency = max(0.0, 1.0 - hours_ago / 720.0)

        tier_weight = weights.get(item.tier, 0.5)

        return importance * 0.5 + recency * 0.3 + tier_weight * 0.2

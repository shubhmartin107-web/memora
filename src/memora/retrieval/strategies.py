from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from memora.core.memory import MemoryItem, MemoryTier


@dataclass
class RetrievalContext:
    query: str | None = None
    embedding: list[float] | None = None
    tags: list[str] | None = field(default_factory=list)
    importance_min: float | None = None
    source: str | None = None
    time_start: datetime | None = None
    time_end: datetime | None = None
    limit: int = 30
    tiers: list[MemoryTier] | None = None


@dataclass
class RetrievalResult:
    items: list[MemoryItem] = field(default_factory=list)
    tier_breakdown: dict[str, int] = field(default_factory=dict)
    total_candidates: int = 0


class RetrievalStrategy(ABC):
    @abstractmethod
    async def retrieve(self, ctx: RetrievalContext, stores: dict[MemoryTier, Any]) -> RetrievalResult:
        ...


@dataclass
class MultiTierRetrieval(RetrievalStrategy):
    tier_order: list[MemoryTier] = field(default_factory=lambda: [
        MemoryTier.WORKING,
        MemoryTier.STRUCTURED,
        MemoryTier.SEMANTIC,
        MemoryTier.EPISODIC,
    ])
    working_weight: float = 1.0
    structured_weight: float = 0.9
    semantic_weight: float = 0.8
    episodic_weight: float = 0.7

    async def retrieve(self, ctx: RetrievalContext, stores: dict[MemoryTier, Any]) -> RetrievalResult:
        from memora.retrieval.reranker import Reranker

        all_items: list[MemoryItem] = []
        tier_breakdown: dict[str, int] = {}
        tiers = ctx.tiers or self.tier_order

        for tier in tiers:
            store = stores.get(tier)
            if store is None:
                continue

            tier_items = await self._query_tier(store, tier, ctx)
            all_items.extend(tier_items)
            tier_breakdown[tier.value] = len(tier_items)

        reranker = Reranker()
        reranked = reranker.rerank(
            all_items,
            weights={
                MemoryTier.WORKING: self.working_weight,
                MemoryTier.STRUCTURED: self.structured_weight,
                MemoryTier.SEMANTIC: self.semantic_weight,
                MemoryTier.EPISODIC: self.episodic_weight,
            },
        )

        return RetrievalResult(
            items=reranked[: ctx.limit],
            tier_breakdown=tier_breakdown,
            total_candidates=len(all_items),
        )

    async def _query_tier(self, store: Any, tier: MemoryTier, ctx: RetrievalContext) -> list[MemoryItem]:
        try:
            if tier == MemoryTier.WORKING:
                return await store.retrieve(
                    query=ctx.query,
                    tags=ctx.tags,
                    importance_min=ctx.importance_min,
                    source=ctx.source,
                    limit=ctx.limit,
                )
            elif tier == MemoryTier.EPISODIC:
                return await store.retrieve(
                    query=ctx.query,
                    tags=ctx.tags,
                    importance_min=ctx.importance_min,
                    source=ctx.source,
                    limit=ctx.limit,
                )
            elif tier == MemoryTier.SEMANTIC:
                return await store.retrieve(
                    query_text=ctx.query,
                    embedding=ctx.embedding,
                    importance_min=ctx.importance_min,
                    source=ctx.source,
                    limit=ctx.limit,
                )
            elif tier == MemoryTier.STRUCTURED:
                return await store.retrieve(
                    query=ctx.query,
                    source=ctx.source,
                    limit=ctx.limit,
                )
        except Exception:
            return []
        return []


@dataclass
class FocusRetrieval(RetrievalStrategy):
    tier: MemoryTier = MemoryTier.WORKING

    async def retrieve(self, ctx: RetrievalContext, stores: dict[MemoryTier, Any]) -> RetrievalResult:
        store = stores.get(self.tier)
        if store is None:
            return RetrievalResult()

        items = await self._query_store(store, ctx)
        return RetrievalResult(
            items=items[: ctx.limit],
            tier_breakdown={self.tier.value: len(items)},
            total_candidates=len(items),
        )

    async def _query_store(self, store: Any, ctx: RetrievalContext) -> list[MemoryItem]:
        try:
            return await store.retrieve(
                query=ctx.query,
                tags=ctx.tags,
                importance_min=ctx.importance_min,
                source=ctx.source,
                limit=ctx.limit,
            )
        except Exception:
            return []


@dataclass
class TemporalRetrieval(RetrievalStrategy):
    async def retrieve(self, ctx: RetrievalContext, stores: dict[MemoryTier, Any]) -> RetrievalResult:
        if ctx.time_start is None and ctx.time_end is None:
            strat = MultiTierRetrieval()
            return await strat.retrieve(ctx, stores)

        all_items: list[MemoryItem] = []
        tier_breakdown: dict[str, int] = {}

        for tier, store in stores.items():
            try:
                items: list[MemoryItem] = []
                if tier == MemoryTier.WORKING:
                    items = await store.retrieve(
                        query=ctx.query, tags=ctx.tags, source=ctx.source, limit=ctx.limit,
                    )
                elif tier == MemoryTier.EPISODIC:
                    items = await store.retrieve(
                        query=ctx.query, tags=ctx.tags, source=ctx.source,
                        time_start=ctx.time_start, time_end=ctx.time_end, limit=ctx.limit,
                    )
                elif tier == MemoryTier.SEMANTIC:
                    items = await store.retrieve(
                        query_text=ctx.query, embedding=ctx.embedding,
                        source=ctx.source, limit=ctx.limit,
                    )
                elif tier == MemoryTier.STRUCTURED:
                    items = await store.retrieve(
                        query=ctx.query, source=ctx.source, limit=ctx.limit,
                    )

                items = [i for i in items if self._in_range(i.timestamp, ctx.time_start, ctx.time_end)]
                all_items.extend(items)
                tier_breakdown[tier.value] = len(items)
            except Exception:
                continue

        from memora.retrieval.reranker import Reranker
        reranked = Reranker().rerank(all_items)
        return RetrievalResult(
            items=reranked[: ctx.limit],
            tier_breakdown=tier_breakdown,
            total_candidates=len(all_items),
        )

    @staticmethod
    def _in_range(ts: datetime, start: datetime | None, end: datetime | None) -> bool:
        if start and ts < start:
            return False
        if end and ts > end:
            return False
        return True


@dataclass
class ContextualRetrieval(RetrievalStrategy):
    base_strategy: RetrievalStrategy = field(default_factory=MultiTierRetrieval)

    async def retrieve(self, ctx: RetrievalContext, stores: dict[MemoryTier, Any]) -> RetrievalResult:
        working_store = stores.get(MemoryTier.WORKING)

        if working_store and ctx.query:
            try:
                working_items = await working_store.retrieve(
                    query=ctx.query, limit=5,
                )
                if working_items:
                    ctx.importance_min = max(
                        (ctx.importance_min or 0),
                        max(i.importance for i in working_items) - 0.2,
                    )
            except Exception:
                pass

        return await self.base_strategy.retrieve(ctx, stores)

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from memora.config import MemoraConfig
from memora.core.episodic import EpisodicMemory
from memora.core.memory import MemoryItem, MemoryTier
from memora.core.semantic import SemanticMemory
from memora.core.structured import StructuredMemory
from memora.core.working import WorkingMemory
from memora.retrieval.strategies import (
    MultiTierRetrieval,
    RetrievalContext,
)


@dataclass
class AgentMessage:
    role: str
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)
    metadata: dict[str, Any] = field(default_factory=dict)


class MemoraAgent:
    def __init__(
        self,
        config: MemoraConfig | None = None,
        source: str = "default_agent",
    ):
        self.config = config or MemoraConfig()
        self.source = source
        self.working = WorkingMemory(self.config)
        self.episodic = EpisodicMemory(self.config)
        self.semantic = SemanticMemory(self.config)
        self.structured = StructuredMemory(self.config)
        self.retrieval = MultiTierRetrieval()
        self._conversation_history: list[AgentMessage] = []

    @property
    def tiers(self) -> dict[MemoryTier, Any]:
        return {
            MemoryTier.WORKING: self.working,
            MemoryTier.EPISODIC: self.episodic,
            MemoryTier.SEMANTIC: self.semantic,
            MemoryTier.STRUCTURED: self.structured,
        }

    async def observe(self, observation: str, importance: float | None = None) -> str:
        if importance is None:
            importance = self._estimate_importance(observation)
        msg = AgentMessage(role="observation", content=observation)
        self._conversation_history.append(msg)
        return await self.working.store(
            content=observation,
            importance=importance,
            source=self.source,
            tags=["observation"],
        )

    async def remember(
        self,
        query: str | None = None,
        embedding: list[float] | None = None,
        limit: int = 20,
    ) -> list[MemoryItem]:
        ctx = RetrievalContext(
            query=query,
            embedding=embedding,
            limit=limit,
        )
        result = await self.retrieval.retrieve(ctx, self.tiers)
        return result.items

    async def think(self, thought: str, importance: float = 0.6) -> str:
        msg = AgentMessage(role="thought", content=thought)
        self._conversation_history.append(msg)
        return await self.working.store(
            content=thought,
            importance=importance,
            source=self.source,
            tags=["thought"],
        )

    async def act(self, action: str, result: str, importance: float = 0.7) -> str:
        episode_content = f"Action: {action}\nResult: {result}"
        msg = AgentMessage(role="action", content=episode_content)
        self._conversation_history.append(msg)

        w_id = await self.working.store(
            content=episode_content,
            importance=importance,
            source=self.source,
            tags=["action"],
        )
        return w_id

    async def store_fact(
        self,
        subject: str,
        predicate: str,
        obj: Any,
        importance: float = 0.8,
    ) -> str:
        return await self.structured.store_fact(
            subject=subject,
            predicate=predicate,
            obj=obj,
            importance=importance,
            source=self.source,
        )

    async def get_context(self, query: str | None = None, limit: int = 30) -> str:
        items = await self.remember(query=query, limit=limit)
        if not items:
            return ""
        lines = []
        for item in items:
            content = item.content if isinstance(item.content, str) else str(item.content)
            lines.append(f"[{item.tier.value}|{item.importance:.1f}] {content}")
        return "\n".join(lines)

    def get_conversation_history(self) -> list[AgentMessage]:
        return list(self._conversation_history)

    async def episode_complete(self) -> str:
        history_text = "\n".join(
            f"[{m.role}] {m.content}" for m in self._conversation_history[-20:]
        )
        importance = max(
            (getattr(i, "importance", 0.5) for i in self._conversation_history[-20:]),
            default=0.5,
        )
        eid = await self.episodic.store_episode(
            content=history_text,
            importance=importance,
            source=self.source,
            tags=["episode"],
        )
        self._conversation_history.clear()
        return eid

    async def compact_all(self) -> dict[str, int]:
        total = 0
        for store in [self.working, self.episodic, self.semantic, self.structured]:
            try:
                r = await store.compact()
                total += r.items_removed if hasattr(r, "items_removed") else 0
            except Exception:
                pass
        return {"removed": total}

    async def close(self) -> None:
        for store in [self.working, self.episodic, self.semantic, self.structured]:
            await store.close()

    @staticmethod
    def _estimate_importance(text: str) -> float:
        keywords = [
            "important", "critical", "urgent", "key", "essential",
            "remember", "never", "always", "must", "required",
            "fact", "decision", "rule", "preference", "secret",
            "password", "api_key", "token", "credential",
        ]
        lower = text.lower()
        matches = sum(1 for kw in keywords if kw in lower)
        length_bonus = min(0.2, len(text) / 5000)
        return min(1.0, 0.3 + matches * 0.12 + length_bonus)

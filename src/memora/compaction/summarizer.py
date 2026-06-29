from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from memora.core.memory import MemoryItem


@dataclass
class Summarizer:
    provider: Any = None

    async def summarize_items(self, items: list[MemoryItem]) -> str:
        if self.provider is not None:
            return await self._llm_summarize(items)
        return self._concis_summarize(items)

    async def _llm_summarize(self, items: list[MemoryItem]) -> str:
        texts = []
        for item in items:
            content = item.content if isinstance(item.content, str) else str(item.content)
            texts.append(f"[{item.importance:.1f}] {content}")
        prompt = (
            "Summarize the following conversation/observation fragments "
            "into a concise narrative preserving key facts, decisions, and insights.\n\n"
            + "\n".join(texts)
        )
        return await self.provider.generate(prompt)

    def _concis_summarize(self, items: list[MemoryItem]) -> str:
        lines = []
        for item in sorted(items, key=lambda i: i.importance, reverse=True):
            content = item.content if isinstance(item.content, str) else str(item.content)
            lines.append(f"(imp={item.importance:.1f}) {content}")
        return "\n".join(lines)

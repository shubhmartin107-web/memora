from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING

from memora.core.memory import MemoryItem

if TYPE_CHECKING:
    from memora.core.memory import MemoryStore


@dataclass
class CompactionResult:
    items_removed: int = 0
    items_created: int = 0
    items_preserved: int = 0

    @property
    def compression_ratio(self) -> float:
        total_in = self.items_removed + self.items_preserved
        total_out = self.items_created + self.items_preserved
        if total_in == 0:
            return 1.0
        return total_out / total_in


class CompactionStrategy(ABC):
    @abstractmethod
    async def apply(self, store: MemoryStore) -> CompactionResult:
        ...


@dataclass
class TimeWindowCompaction(CompactionStrategy):
    time_window_minutes: int = 60
    max_items_per_window: int = 1
    preserve_importance_above: float = 0.8

    async def apply(self, store: MemoryStore) -> CompactionResult:

        result = CompactionResult()
        all_items = await store.retrieve(limit=10000)

        if not all_items:
            return result

        windows: dict[tuple[int, int, int], list[MemoryItem]] = {}
        for item in all_items:
            ts = item.timestamp
            window_key = (
                ts.year, ts.month, ts.day,
                ts.hour // (self.time_window_minutes // 60),
                ts.minute // (self.time_window_minutes % 60) if self.time_window_minutes < 60 else 0,
            )
            windows.setdefault(window_key, []).append(item)

        ids_to_delete: list[str] = []
        ids_to_preserve: list[str] = []

        for window_items in windows.values():
            high_imp = [i for i in window_items if i.importance >= self.preserve_importance_above]
            low_imp = [i for i in window_items if i.importance < self.preserve_importance_above]

            for hi in high_imp:
                ids_to_preserve.append(hi.id)

            if low_imp:
                best = max(low_imp, key=lambda i: i.importance)
                ids_to_preserve.append(best.id)
                ids_to_delete.extend(i.id for i in low_imp if i.id != best.id)

        if ids_to_delete:
            await store.delete_many(ids_to_delete) if hasattr(store, 'delete_many') else None

        result.items_removed = len(ids_to_delete)
        result.items_preserved = len(ids_to_preserve)
        result.items_created = 0
        return result


@dataclass
class ImportanceThresholdCompaction(CompactionStrategy):
    importance_min: float = 0.2
    delete_low_importance: bool = True

    async def apply(self, store: MemoryStore) -> CompactionResult:

        all_items = await store.retrieve(limit=10000)
        result = CompactionResult()

        to_delete = [i for i in all_items if i.importance < self.importance_min]
        to_keep = [i for i in all_items if i.importance >= self.importance_min]

        if self.delete_low_importance and to_delete:
            ids = [i.id for i in to_delete]
            await store.delete_many(ids)

        result.items_removed = len(to_delete)
        result.items_preserved = len(to_keep)
        result.items_created = 0
        return result


@dataclass
class SemanticClusteringCompaction(CompactionStrategy):
    similarity_threshold: float = 0.85
    max_clusters: int = 20

    async def apply(self, store: MemoryStore) -> CompactionResult:
        all_items = await store.retrieve(limit=10000)
        result = CompactionResult()

        items_with_embeddings = [i for i in all_items if i.embedding]
        [i for i in all_items if not i.embedding]

        if not items_with_embeddings:
            return result


        clusters: list[list[MemoryItem]] = []
        used: set[str] = set()

        for item in items_with_embeddings:
            if item.id in used:
                continue
            cluster = [item]
            used.add(item.id)
            for other in items_with_embeddings:
                if other.id in used:
                    continue
                sim = self._cosine_similarity(item.embedding, other.embedding)
                if sim >= self.similarity_threshold:
                    cluster.append(other)
                    used.add(other.id)
            clusters.append(cluster)

        to_delete: list[str] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            best = max(cluster, key=lambda i: i.importance)
            to_delete.extend(i.id for i in cluster if i.id != best.id)

        if to_delete:
            await store.delete_many(to_delete)

        result.items_removed = len(to_delete)
        result.items_preserved = len(all_items) - len(to_delete)
        result.items_created = 0
        return result

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        import numpy as np
        va = np.array(a, dtype=np.float64)
        vb = np.array(b, dtype=np.float64)
        dot = float(np.dot(va, vb))
        na = float(np.linalg.norm(va))
        nb = float(np.linalg.norm(vb))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)


@dataclass
class HierarchicalSummarization(CompactionStrategy):
    max_items_before_summary: int = 50
    items_per_summary: int = 10
    preserve_importance_above: float = 0.9

    async def apply(self, store: MemoryStore) -> CompactionResult:
        all_items = await store.retrieve(limit=10000)
        result = CompactionResult()

        if len(all_items) <= self.max_items_before_summary:
            return result

        high_imp = [i for i in all_items if i.importance >= self.preserve_importance_above]
        low_imp = [i for i in all_items if i.importance < self.preserve_importance_above]

        to_delete: list[str] = []
        preserved: list[str] = [i.id for i in high_imp]

        for i in range(0, len(low_imp), self.items_per_summary):
            batch = low_imp[i:i + self.items_per_summary]
            if not batch:
                continue
            best = max(batch, key=lambda x: x.importance)
            to_delete.extend(x.id for x in batch if x.id != best.id)
            preserved.append(best.id)

        if to_delete:
            await store.delete_many(to_delete)

        result.items_removed = len(to_delete)
        result.items_preserved = len(preserved)
        result.items_created = 0
        return result

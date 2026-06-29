from __future__ import annotations

import uuid
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, ClassVar

from pydantic import BaseModel, Field


class MemoryTier(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    STRUCTURED = "structured"


class MemoryItem(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    tier: MemoryTier
    content: str | dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    embedding: list[float] | None = None
    ttl: timedelta | None = None
    parent_id: str | None = None
    children: list[str] = Field(default_factory=list)
    source: str = "default"
    tags: list[str] = Field(default_factory=list)

    def is_expired(self) -> bool:
        if self.ttl is None:
            return False
        return datetime.utcnow() > self.timestamp + self.ttl

    def to_dict(self) -> dict[str, Any]:
        d = self.model_dump()
        d["timestamp"] = self.timestamp.isoformat()
        if self.ttl is not None:
            d["ttl_seconds"] = int(self.ttl.total_seconds())
        else:
            d["ttl_seconds"] = None
        del d["ttl"]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MemoryItem:
        if "ttl_seconds" in data and data["ttl_seconds"] is not None:
            data["ttl"] = timedelta(seconds=data["ttl_seconds"])
        elif "ttl" in data and isinstance(data.get("ttl"), (int, float)):
            data["ttl"] = timedelta(seconds=data["ttl"])
        elif "ttl" not in data or data.get("ttl") is None:
            data["ttl"] = None
        data.pop("ttl_seconds", None)
        if isinstance(data.get("timestamp"), str):
            data["timestamp"] = datetime.fromisoformat(data["timestamp"])
        return cls(**data)


class MemoryStats(BaseModel):
    total_items: int = 0
    items_by_tier: dict[str, int] = Field(default_factory=dict)
    oldest_item: datetime | None = None
    newest_item: datetime | None = None
    total_storage_bytes: int = 0


class MemoryStore:
    tier: ClassVar[MemoryTier]

    async def store(self, item: MemoryItem) -> str:
        raise NotImplementedError

    async def retrieve(self, query: Any) -> list[MemoryItem]:
        raise NotImplementedError

    async def delete(self, item_id: str) -> bool:
        raise NotImplementedError

    async def delete_many(self, item_ids: list[str]) -> int:
        raise NotImplementedError

    async def get(self, item_id: str) -> MemoryItem | None:
        raise NotImplementedError

    async def count(self) -> int:
        raise NotImplementedError

    async def stats(self) -> MemoryStats:
        raise NotImplementedError

    async def clear(self) -> None:
        raise NotImplementedError

    async def compact(self, strategy: Any) -> int:
        raise NotImplementedError

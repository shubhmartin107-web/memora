from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from memora import MemoryItem, MemoryTier
from memora.agent.base import MemoraAgent

app = FastAPI(
    title="Memora Memory Service",
    version="0.1.0",
    description="Persistent hierarchical memory for AI agents",
)

agents: dict[str, MemoraAgent] = {}


class StoreRequest(BaseModel):
    agent_id: str = "default"
    content: str
    tier: str = "working"
    importance: float = 0.5
    tags: list[str] = []


class StoreResponse(BaseModel):
    id: str
    tier: str


class QueryRequest(BaseModel):
    agent_id: str = "default"
    query: str | None = None
    tier: str | None = None
    limit: int = 20


class QueryResponse(BaseModel):
    items: list[dict[str, Any]]
    total: int


class FactRequest(BaseModel):
    agent_id: str = "default"
    subject: str
    predicate: str
    obj: Any
    importance: float = 0.8


@app.on_event("startup")
async def startup():
    pass


def _get_agent(agent_id: str = "default") -> MemoraAgent:
    if agent_id not in agents:
        agents[agent_id] = MemoraAgent(source=agent_id)
    return agents[agent_id]


@app.post("/store", response_model=StoreResponse)
async def store_memory(req: StoreRequest):
    agent = _get_agent(req.agent_id)
    tier_map = {
        "working": agent.working,
        "episodic": agent.episodic,
        "semantic": agent.semantic,
        "structured": agent.structured,
    }
    store = tier_map.get(req.tier)
    if not store:
        raise HTTPException(400, f"Invalid tier: {req.tier}")

    item = MemoryItem(
        tier=MemoryTier(req.tier),
        content=req.content,
        importance=req.importance,
        source=req.agent_id,
        tags=req.tags,
    )
    item_id = await store.store(item)
    return StoreResponse(id=item_id, tier=req.tier)


@app.post("/query", response_model=QueryResponse)
async def query_memory(req: QueryRequest):
    agent = _get_agent(req.agent_id)
    items = await agent.remember(query=req.query, limit=req.limit)
    return QueryResponse(
        items=[i.to_dict() for i in items],
        total=len(items),
    )


@app.post("/facts")
async def store_fact(req: FactRequest):
    agent = _get_agent(req.agent_id)
    fact_id = await agent.store_fact(
        subject=req.subject,
        predicate=req.predicate,
        obj=req.obj,
        importance=req.importance,
    )
    return {"id": fact_id}


@app.get("/stats")
async def get_stats(agent_id: str = "default"):
    agent = _get_agent(agent_id)
    return {
        "working": (await agent.working.stats()).model_dump(),
        "episodic": (await agent.episodic.stats()).model_dump(),
        "semantic": (await agent.semantic.stats()).model_dump(),
        "structured": (await agent.structured.stats()).model_dump(),
    }


@app.post("/compact")
async def compact(agent_id: str = "default"):
    agent = _get_agent(agent_id)
    result = await agent.compact_all()
    return result


@app.delete("/clear")
async def clear(agent_id: str = "default", tier: str | None = None):
    agent = _get_agent(agent_id)
    if tier and tier in ("working", "episodic", "semantic", "structured"):
        tier_map = {
            "working": agent.working,
            "episodic": agent.episodic,
            "semantic": agent.semantic,
            "structured": agent.structured,
        }
        await tier_map[tier].clear()
    else:
        for t in [agent.working, agent.episodic, agent.semantic, agent.structured]:
            await t.clear()
    return {"cleared": True}

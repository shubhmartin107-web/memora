# Memora API Reference

## Core Data Types

### `MemoryTier`
```python
class MemoryTier(str, Enum):
    WORKING = "working"
    EPISODIC = "episodic"
    SEMANTIC = "semantic"
    STRUCTURED = "structured"
```

### `MemoryItem`
```python
class MemoryItem(BaseModel):
    id: str                    # UUID hex
    tier: MemoryTier
    content: str | dict
    metadata: dict
    timestamp: datetime
    importance: float          # 0.0–1.0
    embedding: list[float] | None
    ttl: timedelta | None
    parent_id: str | None
    children: list[str]
    source: str
    tags: list[str]
```

## Memory Tiers

### `WorkingMemory`
```python
working.store(content, importance=0.5, metadata=None, source="default", tags=None, ttl_minutes=30) -> str
working.retrieve(query=None, tags=None, importance_min=None, source=None, limit=20) -> list[MemoryItem]
working.get(item_id) -> MemoryItem | None
working.delete(item_id) -> bool
working.delete_many(item_ids) -> int
working.count() -> int
working.clear()
working.close()
```

### `EpisodicMemory`
```python
episodic.store_episode(content, importance=0.5, metadata=None, source="default", tags=None, children=None) -> str
episodic.retrieve(query=None, tags=None, importance_min=None, source=None, time_start=None, time_end=None, limit=20) -> list[MemoryItem]
# ... same as WorkingMemory
```

### `SemanticMemory`
```python
semantic.store_concept(text, embedding, importance=0.5, metadata=None, source="default", tags=None) -> str
semantic.retrieve(query_text=None, embedding=None, tags=None, importance_min=None, source=None, limit=10) -> list[MemoryItem]
semantic.search_similar(embedding, top_k=10) -> list[tuple[MemoryItem, float]]
# ... same as WorkingMemory
```

### `StructuredMemory`
```python
structured.store_fact(subject, predicate, obj, importance=0.5, metadata=None, source="default", tags=None) -> str
structured.store_entity(name, entity_type, properties=None, source="default") -> str
structured.store_relation(source_entity_id, target_entity_id, relation_type, properties=None, source="default") -> str
structured.retrieve(query=None, subject=None, predicate=None, source=None, limit=20) -> list[MemoryItem]
structured.query_facts(subject=None, predicate=None) -> list[dict]
# ... same as WorkingMemory
```

## Agent Integration

### `MemoraAgent`
```python
agent = MemoraAgent(config=None, source="default_agent")
agent.observe(observation, importance=None) -> str
agent.remember(query=None, embedding=None, limit=20) -> list[MemoryItem]
agent.think(thought, importance=0.6) -> str
agent.act(action, result, importance=0.7) -> str
agent.store_fact(subject, predicate, obj, importance=0.8) -> str
agent.get_context(query=None, limit=30) -> str
agent.get_conversation_history() -> list[AgentMessage]
agent.episode_complete() -> str
agent.compact_all() -> dict
agent.close()
```

### `ReActAgent`
```python
agent = ReActAgent(provider, system_prompt="...", config=None, source="react_agent", max_steps=15)
agent.run(task, tools=None) -> str
```

## Storage Backends

### `SQLiteBackend`
```python
SQLiteBackend(config=None)
# Implements all StorageBackend methods
# Additional: store_entity, store_relation
```

### `LanceDBBackend`
```python
LanceDBBackend(config=None)
# Implements all StorageBackend methods
# Additional: search_similar(embedding, tier=None, top_k=10) -> list[tuple[MemoryItem, float]]
```

## Compaction Strategies

```python
TimeWindowCompaction(time_window_minutes=60, max_items_per_window=1, preserve_importance_above=0.8)
ImportanceThresholdCompaction(importance_min=0.2, delete_low_importance=True)
SemanticClusteringCompaction(similarity_threshold=0.85, max_clusters=20)
HierarchicalSummarization(max_items_before_summary=50, items_per_summary=10, preserve_importance_above=0.9)
```

All strategies have `apply(store) -> CompactionResult`.

## Retrieval Strategies

```python
MultiTierRetrieval(tier_order=[WORKING, STRUCTURED, SEMANTIC, EPISODIC])
FocusRetrieval(tier=WORKING)
TemporalRetrieval()
ContextualRetrieval(base_strategy=MultiTierRetrieval())
```

All strategies have `retrieve(ctx: RetrievalContext, stores) -> RetrievalResult`.

## LLM Providers

```python
GroqProvider(config=None)
GeminiProvider(config=None)
DeepSeekProvider(config=None)
OllamaProvider(config=None)
ProviderChain(providers, fallback_on_error=True)
```

Each provider implements: `generate(prompt) -> str`, `embed(text) -> list[float]`.

## REST API (Optional)

Requires `pip install memora[server]`.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/store` | POST | Store a memory item |
| `/query` | POST | Query across all tiers |
| `/facts` | POST | Store a structured fact |
| `/stats` | GET | Get storage statistics |
| `/compact` | POST | Trigger compaction |
| `/clear` | DELETE | Clear memory |

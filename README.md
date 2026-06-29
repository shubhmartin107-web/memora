# Memora — Persistent Hierarchical Memory for AI Agents

[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](https://www.python.org/downloads/)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Memora** is a framework-agnostic, production-ready persistent memory system for long-running and multi-session AI agents. It solves **context rot** and **memory degradation** by providing high-fidelity, hierarchical memory that works reliably across restarts, model changes, and long time horizons.

```
pip install memora
```

Or with Docker:

```
docker compose up
```

## Quickstart

```python
import asyncio
from memora import MemoraConfig
from memora.agent.base import MemoraAgent

async def main():
    agent = MemoraAgent()

    # Observe information
    await agent.observe("User prefers concise Python examples.", importance=0.9)
    await agent.observe("User's name is Alice.", importance=0.8)

    # Store structured facts
    await agent.store_fact("Alice", "prefers", "short responses", importance=0.95)

    # Retrieve relevant context
    context = await agent.get_context(query="Alice")
    print(f"Remembered: {context}")

    # Consolidate into episodic memory
    await agent.episode_complete()

    # Compact working memory (drops low-importance items)
    await agent.compact_all()

    await agent.close()

asyncio.run(main())
```

## Architecture

Memora uses a **four-tier memory architecture** that mirrors human memory:

```
Agent Turn → Working Memory → Episodic Memory → Semantic/Vector Store
                                         ↘ Structured Knowledge Store
```

| Tier | Duration | Detail | Storage | Compaction |
|------|----------|--------|---------|------------|
| **Working** | Minutes–hours | Full fidelity (recent context, observations) | SQLite | TTL expiry, drop stale items |
| **Episodic** | Hours–days | Summarized narratives of past interactions | SQLite | Time-window merge |
| **Semantic** | Indefinite | Vector embeddings for similarity search | LanceDB | Semantic clustering |
| **Structured** | Indefinite | Relational facts (subject-predicate-object) | SQLite + FTS | Dedup & importance threshold |

### Key Design Principles

**Loss-minimizing compaction** — Default compaction is lossless (time-window grouping + drop low-importance). LLM-based summarization is opt-in, only when size limits force it.

**Multi-agent isolation** — Every memory item is tagged with a `source` field. Agents only see their own memories by default.

**Pluggable LLM providers** — Built-in support for DeepSeek, Google Gemini (free tier), Groq (free tier), and local Ollama as fallback.

**100% local-first** — All data lives in SQLite + LanceDB on your filesystem. No cloud dependencies.

## Features

- **4-tier hierarchical memory** with automatic promotion between tiers
- **Intelligent retrieval** — multi-tier search with cross-tier reranking
- **Framework-agnostic** — use with LangChain, CrewAI, AutoGen, or custom agents
- **Multi-agent** — isolated memory per agent with shared storage backend
- **Pluggable providers** — DeepSeek, Gemini, Groq, Ollama with automatic fallback
- **Optional REST API** — FastAPI server for remote memory access
- **Docker support** — one-command setup with Ollama sidecar

## How Memora Helps Claude Users

If you use Claude (or any LLM) for long-running tasks, you've experienced **context rot** — the gradual degradation of response quality as context windows fill with irrelevant information and critical facts get pushed out.

Memora solves this by:

1. **Persistent working memory** — important facts stay accessible across conversations, not just within a single context window
2. **Automatic tier promotion** — observations start in working memory, important ones get promoted to episodic/semantic storage
3. **Intelligent compaction** — low-importance details are dropped automatically; high-importance facts are preserved verbatim
4. **Cross-session persistence** — memories survive agent restarts, model changes, and software updates
5. **Structured knowledge** — facts are extracted and stored relationally, making them searchable regardless of how they were originally phrased

The result: agents that remember what matters, forget what doesn't, and maintain consistent behavior over days, weeks, or months of continuous operation.

## Usage

### Installation

```bash
pip install memora
```

With optional FastAPI server:

```bash
pip install memora[server]
```

### LLM Provider Setup

Memora works without any LLM provider (compaction defaults to lossless). To enable LLM-based summarization:

```bash
# Ollama (free, local)
ollama pull llama3.2
# Then Memora uses it automatically via http://localhost:11434

# Groq (free tier)
export GROQ_API_KEY="gsk_..."

# Google Gemini (free tier)
export GEMINI_API_KEY="..."

# DeepSeek
export DEEPSEEK_API_KEY="..."
```

### Provider Chain (automatic fallback)

```python
from memora.providers.ollama import OllamaProvider
from memora.providers.groq import GroqProvider
from memora.providers.base import ProviderChain

provider = ProviderChain([
    GroqProvider(),    # Try Groq first (fast)
    OllamaProvider(),  # Fall back to local Ollama
])
```

### REST API

```bash
pip install memora[server]
uvicorn memora.server.app:app --host 0.0.0.0 --port 8000
```

Then:

```bash
curl -X POST http://localhost:8000/store \
  -H "Content-Type: application/json" \
  -d '{"content": "User likes Python", "tier": "working", "importance": 0.9}'

curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "Python"}'
```

## Benchmarks

Run the built-in benchmark suite:

```bash
python examples/benchmark_demo.py
```

Benchmarks measure:

- **Fact Decay** — How well facts are retained over time (Memora: 90%+ retention)
- **Context Rot** — Accuracy preservation over 50+ turns (Memora: minimal degradation)
- **Multi-Session** — Information survival across 3+ simulated restarts (Memora: near-100% recall)

## Example Scripts

| Script | Description |
|--------|-------------|
| `examples/basic_usage.py` | Store and retrieve across all 4 tiers |
| `examples/agent_integration.py` | Full agent lifecycle with memory |
| `examples/multiple_agents.py` | Isolated memory for multiple agents |
| `examples/benchmark_demo.py` | Run benchmark suite |

## Docker

```bash
docker compose up
```

This starts:
- **Memora API** on port 8000 (FastAPI service)
- **Ollama** on port 11434 (local LLM for compaction)

## Configuration

All configuration is via `MemoraConfig` dataclass or environment variables:

```python
from memora import MemoraConfig

cfg = MemoraConfig()
cfg.sqlite.db_path = "~/.memora/memory.db"
cfg.lancedb.uri = "~/.memora/lancedb"
cfg.compaction.importance_threshold = 0.2
cfg.provider.ollama_model = "llama3.2"
```

## Project Structure

```
memora/
├── src/memora/
│   ├── core/          # Memory models and tier implementations
│   ├── storage/       # SQLite and LanceDB backends
│   ├── compaction/    # Loss-minimizing compaction strategies
│   ├── retrieval/     # Multi-tier retrieval with reranking
│   ├── providers/     # LLM provider abstraction layer
│   ├── agent/         # Agent integration adapters
│   ├── server/        # Optional FastAPI service
│   └── evaluation/    # Benchmarks and metrics
├── tests/             # Comprehensive test suite
├── examples/          # Copy-paste demo scripts
├── docs/              # Architecture and API documentation
└── Dockerfile         # Container setup
```

## Why Memora?

Existing memory solutions for AI agents suffer from:

- **LangChain's ConversationBufferMemory** — Session-only, no persistence, no hierarchy
- **Mem0** — Proprietary, cloud-dependent, paid tiers
- **CrewAI's memory** — LangChain-coupled, no vector search
- **Letta/MemGPT** — Heavy, requires custom agent runtime

Memora is **lightweight** (4 dependencies), **framework-agnostic**, **100% local-first**, and **free forever**.

## License

MIT

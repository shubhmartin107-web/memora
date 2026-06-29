from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

MemoryTierLiteral = Literal["working", "episodic", "semantic", "structured"]


@dataclass
class SQLiteConfig:
    db_path: str = os.getenv("MEMORA_SQLITE_PATH", str(Path.home() / ".memora" / "memory.db"))
    wal_mode: bool = True
    cache_size_mb: int = 64


@dataclass
class LanceDBConfig:
    uri: str = os.getenv("MEMORA_LANCEDB_URI", str(Path.home() / ".memora" / "lancedb"))
    embedding_dim: int = 768
    metric: Literal["cosine", "l2"] = "cosine"


@dataclass
class CompactionConfig:
    working_max_items: int = 100
    episodic_max_items: int = 500
    semantic_max_items: int = 5000
    importance_threshold: float = 0.15
    time_window_minutes: int = 60
    auto_compact_working: bool = True
    auto_compact_episodic: bool = True
    auto_compact_semantic: bool = False
    auto_compact_structured: bool = False


@dataclass
class RetrievalConfig:
    top_k_working: int = 20
    top_k_episodic: int = 15
    top_k_semantic: int = 10
    top_k_structured: int = 10
    rerank_top_k: int = 30
    max_total_results: int = 50
    default_tier_order: list[MemoryTierLiteral] = field(
        default_factory=lambda: ["working", "structured", "semantic", "episodic"]
    )


@dataclass
class ProviderConfig:
    default_model: str = "llama3.2"
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "llama-3.1-70b-versatile")
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = os.getenv("OLLAMA_MODEL", "llama3.2")
    provider_order: list[str] = field(
        default_factory=lambda: ["ollama", "groq", "gemini", "deepseek"]
    )
    request_timeout: int = 60


@dataclass
class MemoraConfig:
    sqlite: SQLiteConfig = field(default_factory=SQLiteConfig)
    lancedb: LanceDBConfig = field(default_factory=LanceDBConfig)
    compaction: CompactionConfig = field(default_factory=CompactionConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    provider: ProviderConfig = field(default_factory=ProviderConfig)
    data_dir: str = os.getenv("MEMORA_DATA_DIR", str(Path.home() / ".memora"))

    def ensure_dirs(self) -> None:
        Path(self.data_dir).mkdir(parents=True, exist_ok=True)
        Path(self.sqlite.db_path).parent.mkdir(parents=True, exist_ok=True)
        Path(self.lancedb.uri).mkdir(parents=True, exist_ok=True)

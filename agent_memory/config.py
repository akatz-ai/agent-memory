from __future__ import annotations

from pydantic import BaseModel, Field


class EmbeddingConfig(BaseModel):
    provider: str = "litellm"
    model: str = "text-embedding-3-small"
    dimensions: int = 512
    api_key: str | None = None
    base_url: str | None = None


class RetrievalConfig(BaseModel):
    enabled: bool = True
    model: str = "groq/llama-3.1-8b-instant"
    max_context_words: int = 180
    min_message_words: int = 3


class ConsolidationConfig(BaseModel):
    enabled: bool = True
    model: str = "groq/llama-3.1-8b-instant"
    trigger_every_n_turns: int = 10
    trigger_on_session_end: bool = True
    dedup_threshold: float = 0.3


class IngestionConfig(BaseModel):
    model: str = "anthropic/claude-sonnet-4-6"
    chunk_size_words: int = 400


class MemoryConfig(BaseModel):
    enabled: bool = False
    db_path: str = "~/.agent-memory/default"
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    consolidation: ConsolidationConfig = Field(default_factory=ConsolidationConfig)
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)

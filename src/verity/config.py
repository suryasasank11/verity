"""Application configuration.

One typed settings tree, loaded from environment / .env. This is the whole
reason Hydra was cut from the stack: pydantic-settings gives typed, validated,
nested config with editor autocomplete and zero YAML indirection. In an
interview, "I used typed settings and validated them at startup" is a stronger
answer than "I wired up Hydra" for a service this size.

Nested env vars use a double-underscore delimiter, e.g.:
    RAG_QDRANT__HOST=localhost
    RAG_EMBEDDING__MODEL=BAAI/bge-small-en-v1.5
"""

from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class EmbeddingSettings(BaseModel):
    provider: Literal["sentence_transformers", "openai"] = "sentence_transformers"
    model: str = "BAAI/bge-small-en-v1.5"
    # bge-small is 384-dim; kept explicit so the vector store collection is
    # created with the right size and mismatches fail loudly at startup.
    dim: int = Field(default=384, gt=0)
    batch_size: int = Field(default=32, gt=0)


class LLMSettings(BaseModel):
    provider: Literal["openai"] = "openai"
    model: str = "gpt-4o-mini"
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, gt=0)
    # Priced per 1M tokens; used by the Usage model to estimate cost.
    input_cost_per_1m: float = Field(default=0.15, ge=0.0)
    output_cost_per_1m: float = Field(default=0.60, ge=0.0)
    api_key: str | None = None


class QdrantSettings(BaseModel):
    host: str = "localhost"
    port: int = Field(default=6333, gt=0)
    collection: str = "rag_chunks"


class ChunkingSettings(BaseModel):
    strategy: Literal["recursive", "semantic"] = "recursive"
    chunk_size: int = Field(default=800, gt=0, description="Target chars per chunk.")
    chunk_overlap: int = Field(default=120, ge=0)


class RetrievalSettings(BaseModel):
    top_k: int = Field(default=5, ge=1)
    # Candidates each retriever pulls before fusion, so RRF has depth to work
    # with. Reranker then narrows the fused pool back down to top_k.
    candidate_k: int = Field(default=20, ge=1)
    rrf_k: int = Field(default=60, ge=1, description="RRF smoothing constant.")
    use_reranker: bool = True
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    environment: Literal["dev", "test", "prod"] = "dev"
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    qdrant: QdrantSettings = Field(default_factory=QdrantSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)


@lru_cache
def get_settings() -> Settings:
    """Cached accessor. Import this everywhere instead of constructing Settings,
    so config is read once and the same instance is shared process-wide."""
    return Settings()
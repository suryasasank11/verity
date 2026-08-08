"""Domain models: the typed contracts that flow between every layer.

Nothing in this module imports FastAPI, Qdrant, OpenAI, or any framework.
That is deliberate. The domain layer describes *what* the system passes
around; the infrastructure layers decide *how*. Keeping this file
dependency-free is what lets us swap a vector store or an LLM provider
later without touching business logic.
"""

from __future__ import annotations

import hashlib
from enum import StrEnum          

from pydantic import BaseModel, ConfigDict, Field, computed_field


class RetrieverKind(StrEnum):
    """Which retriever produced a hit. Kept on results so hybrid fusion and
    debugging can see provenance instead of an anonymous blob of chunks."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID = "hybrid"
    RERANKED = "reranked"


class DocumentMetadata(BaseModel):
    """Provenance for a source document. `extra` is an escape hatch for
    corpus-specific fields (e.g. arxiv id, fiscal year) so we never have to
    change the schema to onboard a new dataset."""

    model_config = ConfigDict(extra="forbid")

    source: str = Field(description="Path or URI the document came from.")
    title: str | None = None
    page: int | None = Field(default=None, ge=0)
    extra: dict[str, str] = Field(default_factory=dict)


class Document(BaseModel):
    """A cleaned source document before chunking."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    metadata: DocumentMetadata

    @computed_field  # type: ignore[prop-decorator]
    @property
    def id(self) -> str:
        """Content-addressed id. Two ingests of the same bytes collide on
        purpose — that identity is what the dedup step in ingestion relies on."""
        digest = hashlib.sha256(self.text.encode("utf-8")).hexdigest()
        return f"doc_{digest[:16]}"


class Chunk(BaseModel):
    """A retrievable slice of a document. This is the unit the vector store
    indexes and the retriever returns."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    text: str = Field(min_length=1)
    chunk_index: int = Field(ge=0, description="Ordinal position within the document.")
    metadata: DocumentMetadata

    @computed_field  # type: ignore[prop-decorator]
    @property
    def id(self) -> str:
        """Stable id from parent + position + content, so re-ingesting an
        unchanged document produces identical chunk ids (idempotent upserts)."""
        basis = f"{self.document_id}:{self.chunk_index}:{self.text}"
        digest = hashlib.sha256(basis.encode("utf-8")).hexdigest()
        return f"chunk_{digest[:16]}"


class ScoredChunk(BaseModel):
    """A chunk plus the score and the retriever that surfaced it. Carrying the
    source through the pipeline is what makes hybrid fusion and rerank
    inspectable rather than magic."""

    model_config = ConfigDict(extra="forbid")

    chunk: Chunk
    score: float
    retriever: RetrieverKind


class Query(BaseModel):
    """An inbound question plus retrieval knobs. Filters map onto vector-store
    metadata filtering; they are strings here to stay infrastructure-agnostic."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    filters: dict[str, str] = Field(default_factory=dict)


class Citation(BaseModel):
    """Ties a sentence/claim in the answer back to the chunk that supports it.
    Source attribution is a first-class output, not an afterthought — it is the
    difference between a demo and something a reviewer would trust."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    source: str
    quote: str = Field(description="Verbatim span from the chunk backing the claim.")


class Usage(BaseModel):
    """Token accounting for one generation call, with derived cost."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Timings(BaseModel):
    """Per-stage latency in milliseconds. Broken out by stage because the eval
    layer needs to answer 'where did the time go', not just 'how slow was it'."""

    model_config = ConfigDict(extra="forbid")

    embedding_ms: float = Field(default=0.0, ge=0.0)
    retrieval_ms: float = Field(default=0.0, ge=0.0)
    rerank_ms: float = Field(default=0.0, ge=0.0)
    generation_ms: float = Field(default=0.0, ge=0.0)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def total_ms(self) -> float:
        return self.embedding_ms + self.retrieval_ms + self.rerank_ms + self.generation_ms


class RAGResponse(BaseModel):
    """The full result of answering one query: the answer, the evidence it was
    grounded on, where each claim came from, and what it cost to produce.
    This is the object the API serializes and the eval harness scores."""

    model_config = ConfigDict(extra="forbid")

    query: str
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    contexts: list[ScoredChunk] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    timings: Timings = Field(default_factory=Timings)
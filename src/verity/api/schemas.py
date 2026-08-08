"""API request/response DTOs. Separate from domain models so the wire format can
evolve independently of internal types."""

from __future__ import annotations

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=50)
    filters: dict[str, str] = Field(default_factory=dict)


class CitationOut(BaseModel):
    chunk_id: str
    source: str
    quote: str


class ContextOut(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float
    retriever: str


class UsageOut(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float


class TimingsOut(BaseModel):
    retrieval_ms: float
    rerank_ms: float
    generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    query: str
    answer: str
    citations: list[CitationOut]
    contexts: list[ContextOut]
    usage: UsageOut
    timings: TimingsOut


class SearchHit(BaseModel):
    chunk_id: str
    source: str
    text: str
    score: float
    retriever: str


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHit]


class UploadResponse(BaseModel):
    filename: str
    documents: int
    chunks: int
    total_chunks: int


class DocumentInfo(BaseModel):
    source: str
    chunks: int


class HealthResponse(BaseModel):
    status: str
    environment: str
    collection: str
    chunks: int


class EvalCaseIn(BaseModel):
    query: str
    relevant_chunk_ids: list[str] = Field(default_factory=list)


class EvaluateRequest(BaseModel):
    cases: list[EvalCaseIn]
    k: int = Field(default=5, ge=1)


class EvaluateResponse(BaseModel):
    n_queries: int
    mean_precision: float
    mean_recall: float
    mean_ndcg: float
    p95_total_ms: float
    total_cost_usd: float
"""HTTP endpoints. Thin: parse -> call a component -> map to a DTO. All logic
lives in the pipeline / retrieval / evaluation layers."""

from __future__ import annotations

import tempfile
from collections import Counter
from pathlib import Path

from fastapi import APIRouter, Request, UploadFile

from verity.api.dependencies import Components
from verity.api.schemas import (
    CitationOut,
    ContextOut,
    DocumentInfo,
    EvaluateRequest,
    EvaluateResponse,
    HealthResponse,
    QueryRequest,
    QueryResponse,
    SearchHit,
    SearchResponse,
    TimingsOut,
    UploadResponse,
    UsageOut,
)
from verity.domain.models import RAGResponse
from verity.evaluation.runner import EvalCase, EvalRunner
from verity.ingestion.chunking import chunk_documents
from verity.ingestion.cleaning import clean_and_dedup
from verity.ingestion.loaders import load_path

router = APIRouter()


def _components(request: Request) -> Components:
    return request.app.state.components


def _to_query_response(resp: RAGResponse) -> QueryResponse:
    return QueryResponse(
        query=resp.query,
        answer=resp.answer,
        citations=[CitationOut(chunk_id=c.chunk_id, source=c.source, quote=c.quote)
                   for c in resp.citations],
        contexts=[ContextOut(chunk_id=sc.chunk.id, source=sc.chunk.metadata.source,
                             text=sc.chunk.text, score=sc.score, retriever=sc.retriever.value)
                  for sc in resp.contexts],
        usage=UsageOut(prompt_tokens=resp.usage.prompt_tokens,
                       completion_tokens=resp.usage.completion_tokens,
                       total_tokens=resp.usage.total_tokens, cost_usd=resp.usage.cost_usd),
        timings=TimingsOut(retrieval_ms=resp.timings.retrieval_ms,
                           rerank_ms=resp.timings.rerank_ms,
                           generation_ms=resp.timings.generation_ms,
                           total_ms=resp.timings.total_ms),
    )


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    c = _components(request)
    return HealthResponse(status="ok", environment=c.settings.environment,
                          collection=c.settings.qdrant.collection, chunks=c.store.count())


@router.get("/metrics")
def metrics(request: Request) -> dict:
    c = _components(request)
    counters = request.app.state.counters
    return {"chunks": c.store.count(), **counters}


@router.post("/query", response_model=QueryResponse)
def query(request: Request, body: QueryRequest) -> QueryResponse:
    c = _components(request)
    if body.top_k:
        c.settings.retrieval.top_k = body.top_k
    resp = c.pipeline.answer(body.query)
    request.app.state.counters["queries"] += 1
    return _to_query_response(resp)


@router.get("/search", response_model=SearchResponse)
def search(request: Request, q: str, top_k: int = 5) -> SearchResponse:
    c = _components(request)
    hits = c.retriever.retrieve(q, top_k=top_k)
    return SearchResponse(query=q, hits=[
        SearchHit(chunk_id=h.chunk.id, source=h.chunk.metadata.source,
                  text=h.chunk.text, score=h.score, retriever=h.retriever.value)
        for h in hits])


@router.post("/upload", response_model=UploadResponse)
async def upload(request: Request, file: UploadFile) -> UploadResponse:
    c = _components(request)
    suffix = Path(file.filename or "upload.txt").suffix or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    docs = clean_and_dedup(load_path(tmp_path))
    chunks = chunk_documents(docs)
    if chunks:
        vectors = c.embedder.embed_texts([ch.text for ch in chunks])
        c.store.upsert(chunks, vectors)
        c.reindex()  # refresh the BM25 index with the new chunks
    request.app.state.counters["uploads"] += 1
    return UploadResponse(filename=file.filename or "upload.txt", documents=len(docs),
                          chunks=len(chunks), total_chunks=c.store.count())


@router.get("/documents", response_model=list[DocumentInfo])
def documents(request: Request) -> list[DocumentInfo]:
    c = _components(request)
    counts = Counter(ch.metadata.source for ch in c.store.scroll_chunks())
    return [DocumentInfo(source=s, chunks=n) for s, n in sorted(counts.items())]


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate(request: Request, body: EvaluateRequest) -> EvaluateResponse:
    c = _components(request)
    runner = EvalRunner(lambda q: c.pipeline.answer(q), k=body.k)
    cases = [EvalCase(query=x.query, relevant_chunk_ids=x.relevant_chunk_ids) for x in body.cases]
    report = runner.run(cases)
    n = max(len(report.rows), 1)
    return EvaluateResponse(
        n_queries=report.performance.n,
        mean_precision=sum(r.retrieval.precision for r in report.rows) / n,
        mean_recall=sum(r.retrieval.recall for r in report.rows) / n,
        mean_ndcg=sum(r.retrieval.ndcg for r in report.rows) / n,
        p95_total_ms=report.performance.p95_total_ms,
        total_cost_usd=report.performance.total_cost_usd,
    )
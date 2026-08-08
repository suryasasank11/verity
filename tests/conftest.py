"""Shared test fixtures: an app wired to an in-memory store + stub embedder/LLM,
so the whole API is exercised offline (no Qdrant server, no model download, no
API key)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from verity.api.dependencies import build_components
from verity.api.main import create_app
from verity.config import Settings
from verity.domain.models import Chunk, DocumentMetadata
from verity.generation.base import Completion
from verity.retrieval.rerank import CrossEncoderReranker
from verity.vectorstore.qdrant_store import QdrantVectorStore

DIM = 3


def _vec(text: str) -> list[float]:
    t = text.lower()
    if "attention" in t or "transformer" in t:
        return [1.0, 0.0, 0.0]
    if "cross" in t or "rerank" in t:
        return [0.0, 1.0, 0.0]
    return [0.0, 0.0, 1.0]


class StubEmbedder:
    dim = DIM

    def embed_texts(self, texts):
        return [_vec(t) for t in texts]

    def embed_query(self, text):
        return _vec(text)


class StubLLM:
    """Echoes an answer and cites the first context verbatim, as JSON."""

    def complete(self, messages, *, json_mode=False, temperature=0.0, max_tokens=1024):
        user = messages[-1].content
        cited_id, quote = "", ""
        for line in user.splitlines():
            if line.startswith("[chunk_"):
                cited_id = line.split("]")[0][1:]
            elif cited_id and line and not line.startswith("Question:") and not quote:
                quote = line.strip()[:40]
                break
        payload = {
            "answer": "Stub grounded answer.",
            "citations": [{"chunk_id": cited_id, "quote": quote}] if cited_id else [],
        }
        return Completion(text=json.dumps(payload), prompt_tokens=100, completion_tokens=20)


def _rerank_scores(pairs):
    return [1.0 if "attention" in t.lower() else 0.3 for _q, t in pairs]


@pytest.fixture
def client():
    settings = Settings(
        embedding={"provider": "sentence_transformers", "model": "stub", "dim": DIM},
        retrieval={"top_k": 3, "candidate_k": 5, "use_reranker": True},
        llm={"input_cost_per_1m": 0.15, "output_cost_per_1m": 0.60},
    )
    store = QdrantVectorStore.in_memory(collection="test", dim=DIM)
    store.ensure_collection()
    chunks = [
        Chunk(document_id="d", text="Self-attention lets tokens attend to each other.",
              chunk_index=0, metadata=DocumentMetadata(source="a.md")),
        Chunk(document_id="d", text="A cross-encoder reranks candidates jointly.",
              chunk_index=1, metadata=DocumentMetadata(source="a.md")),
        Chunk(document_id="d", text="Money markets rallied today.",
              chunk_index=2, metadata=DocumentMetadata(source="b.md")),
    ]
    embedder = StubEmbedder()
    store.upsert(chunks, embedder.embed_texts([c.text for c in chunks]))
    components = build_components(
        settings, embedder=embedder, store=store, llm=StubLLM(),
        reranker=CrossEncoderReranker("stub", score_fn=_rerank_scores),
    )
    app = create_app(components=components)
    with TestClient(app) as c:
        c._chunks = chunks
        yield c
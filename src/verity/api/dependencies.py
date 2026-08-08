"""Composition root: build and wire every component from settings.

This is the one place concrete implementations are chosen. Everything is
injectable so tests can substitute a stub embedder / LLM / in-memory store and
exercise the real routes offline. Rebuilding retrieval (reindex) re-reads the
store to refresh the in-memory BM25 index after an upload.
"""

from __future__ import annotations

from verity.config import Settings, get_settings
from verity.embeddings import get_embedder
from verity.embeddings.base import EmbeddingProvider
from verity.generation import get_llm
from verity.generation.base import LLMProvider
from verity.generation.pipeline import RAGPipeline
from verity.retrieval.dense import DenseRetriever
from verity.retrieval.hybrid import HybridRetriever
from verity.retrieval.rerank import CrossEncoderReranker
from verity.retrieval.sparse import BM25Retriever
from verity.vectorstore.base import VectorStore
from verity.vectorstore.qdrant_store import QdrantVectorStore


class Components:
    def __init__(
        self,
        settings: Settings,
        embedder: EmbeddingProvider,
        store: VectorStore,
        llm: LLMProvider,
        reranker: CrossEncoderReranker | None,
    ) -> None:
        self.settings = settings
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.reranker = reranker
        self._build_retrieval()

    def _build_retrieval(self) -> None:
        cfg = self.settings.retrieval
        dense = DenseRetriever(self.embedder, self.store)
        sparse = BM25Retriever.from_chunks(list(self.store.scroll_chunks()))
        self.retriever = HybridRetriever(
            dense, sparse, rrf_k=cfg.rrf_k, candidate_k=cfg.candidate_k
        )
        self.pipeline = RAGPipeline(
            self.retriever, self.llm, settings=self.settings, reranker=self.reranker
        )

    def reindex(self) -> None:
        self._build_retrieval()


def build_components(
    settings: Settings | None = None,
    *,
    embedder: EmbeddingProvider | None = None,
    store: VectorStore | None = None,
    llm: LLMProvider | None = None,
    reranker: CrossEncoderReranker | None = None,
) -> Components:
    settings = settings or get_settings()
    embedder = embedder or get_embedder(settings)
    if store is None:
        store = QdrantVectorStore.from_server(
            settings.qdrant.host, settings.qdrant.port,
            settings.qdrant.collection, settings.embedding.dim,
        )
    store.ensure_collection()
    llm = llm or get_llm(settings)
    if reranker is None and settings.retrieval.use_reranker:
        reranker = CrossEncoderReranker(settings.retrieval.reranker_model)
    return Components(settings, embedder, store, llm, reranker)
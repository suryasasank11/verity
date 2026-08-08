"""Dense retrieval: embed the query, search the vector store.

Thin by design. It owns no ranking logic of its own — the vector store does the
nearest-neighbour work and stamps results as RetrieverKind.DENSE. This is the
component the LoRA-tuned embedder (a later option) would slot into unchanged.
"""

from __future__ import annotations

from verity.domain.models import ScoredChunk
from verity.embeddings.base import EmbeddingProvider
from verity.vectorstore.base import VectorStore


class DenseRetriever:
    def __init__(self, embedder: EmbeddingProvider, store: VectorStore) -> None:
        self._embedder = embedder
        self._store = store

    def retrieve(
        self, query: str, top_k: int, filters: dict[str, str] | None = None
    ) -> list[ScoredChunk]:
        query_vector = self._embedder.embed_query(query)
        return self._store.search(query_vector, top_k=top_k, filters=filters)
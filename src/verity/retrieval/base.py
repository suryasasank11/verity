"""The retriever contract.

A Protocol so the dense, sparse, and hybrid retrievers are interchangeable and
the hybrid retriever can compose the other two without importing their concrete
classes. Everything downstream (the generation pipeline) depends on this, not
on Qdrant or BM25 directly.
"""

from __future__ import annotations

from typing import Protocol

from verity.domain.models import ScoredChunk


class Retriever(Protocol):
    def retrieve(
        self, query: str, top_k: int, filters: dict[str, str] | None = None
    ) -> list[ScoredChunk]:
        ...
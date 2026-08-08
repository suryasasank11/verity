"""The vector store contract.

This ABC is the "swap the store" abstraction made concrete. Retrieval depends
on VectorStore, never on qdrant_client, so replacing Qdrant means writing one
new subclass and changing one factory line — no business logic moves.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from verity.domain.models import Chunk, ScoredChunk


class VectorStore(ABC):
    @abstractmethod
    def ensure_collection(self) -> None:
        """Create the collection if absent. Idempotent."""

    @abstractmethod
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        """Insert or overwrite chunks with their vectors. Returns the count
        written. Must be idempotent on chunk identity: re-upserting an
        unchanged chunk overwrites rather than duplicates."""

    @abstractmethod
    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[ScoredChunk]:
        """Return the top_k nearest chunks, optionally filtered on metadata."""

    @abstractmethod
    def count(self) -> int:
        """Number of vectors currently stored."""
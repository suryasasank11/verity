"""The embedding provider contract.

A Protocol, not a base class: any object with these three members *is* an
EmbeddingProvider, so the SentenceTransformers and OpenAI implementations don't
need to inherit anything, and a two-line stub satisfies it in tests. The
semantic chunker's `embed_fn` is just `provider.embed_texts` — same contract,
no adapter.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class EmbeddingProvider(Protocol):
    @property
    def dim(self) -> int:
        """Vector dimensionality. The vector store creates its collection with
        this size, so a mismatch fails loudly at startup instead of silently
        corrupting search."""
        ...

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of documents/passages."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query. Separate from embed_texts because some models
        (e.g. bge, e5) use an asymmetric query instruction for retrieval."""
        ...
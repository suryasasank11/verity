"""Sparse retrieval with BM25 (Okapi).

Dense retrieval misses exact-term matches — identifiers, rare tokens, acronyms —
because embeddings smooth over surface form. BM25 covers exactly that gap, which
is why the hybrid path fuses the two rather than picking one. The index lives in
memory and is built from the corpus chunks; at portfolio scale that is fine, and
the scaling note in the README covers moving this into a native sparse index.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from verity.domain.models import Chunk, DocumentMetadata, RetrieverKind, ScoredChunk

_TOKEN = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _matches(metadata: DocumentMetadata, filters: dict[str, str]) -> bool:
    for key, value in filters.items():
        actual = getattr(metadata, key, None)
        if actual is None:
            actual = metadata.extra.get(key)
        if str(actual) != str(value):
            return False
    return True


class BM25Retriever:
    def __init__(self, chunks: list[Chunk]) -> None:
        self._chunks = list(chunks)
        self._bm25 = (
            BM25Okapi([_tokenize(c.text) for c in self._chunks]) if self._chunks else None
        )

    @classmethod
    def from_chunks(cls, chunks: list[Chunk]) -> BM25Retriever:
        return cls(chunks)

    def retrieve(
        self, query: str, top_k: int, filters: dict[str, str] | None = None
    ) -> list[ScoredChunk]:
        if self._bm25 is None:
            return []
        scores = self._bm25.get_scores(_tokenize(query))
        scored: list[ScoredChunk] = []
        for chunk, score in zip(self._chunks, scores, strict=True):
            if filters and not _matches(chunk.metadata, filters):
                continue
            scored.append(
                ScoredChunk(chunk=chunk, score=float(score), retriever=RetrieverKind.SPARSE)
            )
        scored.sort(key=lambda s: s.score, reverse=True)
        return scored[:top_k]
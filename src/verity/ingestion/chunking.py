"""Chunking: Documents -> retrievable Chunks.

Two strategies, chosen by config.chunking.strategy:

  recursive  LangChain's RecursiveCharacterTextSplitter. This is the single
             place LangChain earns its keep in Verity: a well-tuned recursive
             splitter that respects paragraph/sentence boundaries is not worth
             reimplementing.

  semantic   Splits where the meaning shifts, detected by distance between
             consecutive sentence embeddings. The embedder is passed in
             (dependency injection) so this module never imports a concrete
             embedding model — keeping chunking swappable and unit-testable
             with a stub embedder.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence

import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter

from verity.config import get_settings
from verity.domain.models import Chunk, Document

# An embedder is any callable that maps texts to vectors. Kept structural so
# neither SentenceTransformers nor OpenAI is imported here.
EmbedFn = Callable[[list[str]], Sequence[Sequence[float]]]

_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


def chunk_documents(docs: list[Document], *, embed_fn: EmbedFn | None = None) -> list[Chunk]:
    cfg = get_settings().chunking
    if cfg.strategy == "semantic":
        if embed_fn is None:
            raise ValueError(
                "semantic chunking requires an embed_fn; pass one or set "
                "RAG_CHUNKING__STRATEGY=recursive"
            )
        return _semantic_chunk(docs, embed_fn, cfg.chunk_size)
    return _recursive_chunk(docs, cfg.chunk_size, cfg.chunk_overlap)


def _recursive_chunk(docs: list[Document], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks: list[Chunk] = []
    for doc in docs:
        index = 0
        for piece in splitter.split_text(doc.text):
            piece = piece.strip()
            if not piece:
                continue
            chunks.append(
                Chunk(document_id=doc.id, text=piece, chunk_index=index, metadata=doc.metadata)
            )
            index += 1
    return chunks


def _split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]


def _cosine_distance(a: Sequence[float], b: Sequence[float]) -> float:
    va = np.asarray(a, dtype=float)
    vb = np.asarray(b, dtype=float)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na == 0.0 or nb == 0.0:
        return 1.0
    return 1.0 - float(np.dot(va, vb) / (na * nb))


def _semantic_chunk(docs: list[Document], embed_fn: EmbedFn, chunk_size: int) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        sentences = _split_sentences(doc.text)
        if not sentences:
            continue
        if len(sentences) == 1:
            chunks.append(
                Chunk(document_id=doc.id, text=sentences[0], chunk_index=0, metadata=doc.metadata)
            )
            continue

        vectors = embed_fn(sentences)
        distances = [
            _cosine_distance(vectors[i], vectors[i + 1]) for i in range(len(sentences) - 1)
        ]
        # Break at the meaning shifts: sentence gaps in the top decile of
        # distance. Falls back gracefully when all gaps are similar.
        threshold = float(np.percentile(distances, 90)) if distances else 1.0

        pieces: list[str] = []
        current: list[str] = [sentences[0]]
        for i in range(1, len(sentences)):
            projected_len = sum(len(s) + 1 for s in current) + len(sentences[i])
            if projected_len > chunk_size or distances[i - 1] >= threshold:
                pieces.append(" ".join(current))
                current = [sentences[i]]
            else:
                current.append(sentences[i])
        pieces.append(" ".join(current))

        for index, piece in enumerate(pieces):
            chunks.append(
                Chunk(document_id=doc.id, text=piece, chunk_index=index, metadata=doc.metadata)
            )
    return chunks
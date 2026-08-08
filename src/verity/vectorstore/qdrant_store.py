"""Qdrant implementation of the VectorStore contract.

Two construction paths: a real server (host/port) for the app, and an in-memory
client for tests and CI — same code, no server required. Point IDs are derived
deterministically from the content-addressed chunk id via UUIDv5, so
re-upserting an unchanged chunk overwrites its point instead of duplicating it.
The original chunk id and all metadata live in the payload, so a search hit can
be rebuilt into a full domain object.
"""


from __future__ import annotations

import uuid
from collections.abc import Iterator

from qdrant_client import QdrantClient, models

from verity.domain.models import Chunk, DocumentMetadata, RetrieverKind, ScoredChunk
from verity.vectorstore.base import VectorStore

# Fixed namespace so chunk_id -> point_id is stable across processes/runs.
_POINT_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

def _payload_to_chunk(payload: dict) -> Chunk:
    metadata = DocumentMetadata(
        source=payload["source"],
        title=payload.get("title"),
        page=payload.get("page"),
        extra=payload.get("extra") or {},
    )
    return Chunk(
        document_id=payload["document_id"],
        text=payload["text"],
        chunk_index=payload["chunk_index"],
        metadata=metadata,
    )

def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_POINT_NAMESPACE, chunk_id))


class QdrantVectorStore(VectorStore):
    def __init__(self, collection: str, dim: int, client: QdrantClient) -> None:
        self._collection = collection
        self._dim = dim
        self._client = client

    @classmethod
    def from_server(cls, host: str, port: int, collection: str, dim: int) -> QdrantVectorStore:
        return cls(collection, dim, QdrantClient(host=host, port=port))

    @classmethod
    def in_memory(cls, collection: str, dim: int) -> QdrantVectorStore:
        return cls(collection, dim, QdrantClient(":memory:"))

    def ensure_collection(self) -> None:
        if not self._client.collection_exists(self._collection):
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config=models.VectorParams(size=self._dim, distance=models.Distance.COSINE),
            )

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> int:
        points = [
            models.PointStruct(
                id=_point_id(chunk.id),
                vector=vector,
                payload={
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index,
                    "text": chunk.text,
                    "source": chunk.metadata.source,
                    "title": chunk.metadata.title,
                    "page": chunk.metadata.page,
                    "extra": chunk.metadata.extra,
                },
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]
        if points:
            self._client.upsert(collection_name=self._collection, points=points)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int,
        filters: dict[str, str] | None = None,
    ) -> list[ScoredChunk]:
        response = self._client.query_points(
            collection_name=self._collection,
            query=query_vector,
            limit=top_k,
            query_filter=_build_filter(filters),
            with_payload=True,
        )
        return [_to_scored_chunk(point) for point in response.points]
    def scroll_chunks(self, batch: int = 256) -> Iterator[Chunk]:
        """Enumerate every stored chunk. Used to (re)build the BM25 index at
        startup / after uploads, and to list documents."""
        offset = None
        while True:
            points, offset = self._client.scroll(
                collection_name=self._collection,
                with_payload=True,
                with_vectors=False,
                limit=batch,
                offset=offset,
            )
            for p in points:
                yield _payload_to_chunk(p.payload or {})
            if offset is None:
                break

    def count(self) -> int:
        return self._client.count(collection_name=self._collection, exact=True).count


def _build_filter(filters: dict[str, str] | None) -> models.Filter | None:
    if not filters:
        return None
    conditions = [
        models.FieldCondition(key=key, match=models.MatchValue(value=value))
        for key, value in filters.items()
    ]
    return models.Filter(must=conditions)


def _to_scored_chunk(point: models.ScoredPoint) -> ScoredChunk:
    payload = point.payload or {}
    metadata = DocumentMetadata(
        source=payload["source"],
        title=payload.get("title"),
        page=payload.get("page"),
        extra=payload.get("extra") or {},
    )
    chunk = Chunk(
        document_id=payload["document_id"],
        text=payload["text"],
        chunk_index=payload["chunk_index"],
        metadata=metadata,
    )
    return ScoredChunk(chunk=chunk, score=point.score, retriever=RetrieverKind.DENSE)
"""Hybrid retrieval via Reciprocal Rank Fusion (RRF).

RRF combines ranked lists using only each item's *rank*, not its raw score, so
it fuses dense (cosine) and sparse (BM25) results without the score-normalization
headaches of trying to add incomparable numbers. Each list contributes
1 / (rrf_k + rank) per item; items that rank well in both lists rise to the top.
That is the whole point of hybrid: a chunk moderately good on both signals beats
a chunk that only one retriever loves.
"""

from __future__ import annotations

from verity.domain.models import RetrieverKind, ScoredChunk
from verity.retrieval.base import Retriever


class HybridRetriever:
    def __init__(
        self,
        dense: Retriever,
        sparse: Retriever,
        rrf_k: int = 60,
        candidate_k: int = 20,
    ) -> None:
        self._dense = dense
        self._sparse = sparse
        self._rrf_k = rrf_k
        self._candidate_k = candidate_k

    def retrieve(
        self, query: str, top_k: int, filters: dict[str, str] | None = None
    ) -> list[ScoredChunk]:
        dense_hits = self._dense.retrieve(query, self._candidate_k, filters)
        sparse_hits = self._sparse.retrieve(query, self._candidate_k, filters)
        fused = self._reciprocal_rank_fusion(dense_hits, sparse_hits)
        return fused[:top_k]

    def _reciprocal_rank_fusion(self, *ranked_lists: list[ScoredChunk]) -> list[ScoredChunk]:
        rrf_scores: dict[str, float] = {}
        chunks_by_id: dict[str, ScoredChunk] = {}
        for hits in ranked_lists:
            for rank, scored in enumerate(hits, start=1):
                cid = scored.chunk.id
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (self._rrf_k + rank)
                chunks_by_id[cid] = scored
        fused = [
            ScoredChunk(
                chunk=chunks_by_id[cid].chunk, score=score, retriever=RetrieverKind.HYBRID
            )
            for cid, score in rrf_scores.items()
        ]
        fused.sort(key=lambda s: s.score, reverse=True)
        return fused
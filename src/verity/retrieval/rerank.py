"""Cross-encoder reranking.

Bi-encoder retrieval (dense) scores query and chunk independently, which is fast
but coarse. A cross-encoder reads the query and chunk *together* and scores
relevance directly — far more accurate, too slow to run over the whole corpus,
exactly right as a final pass over a small fused candidate set. This is the
component the LoRA fine-tune (section 4) improves: same interface, better scores.

The model loads lazily. A score_fn can be injected for tests so the reranking
logic is verifiable without downloading a cross-encoder.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from verity.domain.models import RetrieverKind, ScoredChunk

ScoreFn = Callable[[list[tuple[str, str]]], Sequence[float]]


class CrossEncoderReranker:
    def __init__(self, model_name: str, score_fn: ScoreFn | None = None) -> None:
        self._model_name = model_name
        self._score_fn = score_fn
        self._model = None  # lazy

    def _ensure_score_fn(self) -> ScoreFn:
        if self._score_fn is not None:
            return self._score_fn
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return lambda pairs: self._model.predict(pairs)

    def rerank(
        self, query: str, scored_chunks: list[ScoredChunk], top_k: int
    ) -> list[ScoredChunk]:
        if not scored_chunks:
            return []
        score_fn = self._ensure_score_fn()
        pairs = [(query, sc.chunk.text) for sc in scored_chunks]
        scores = score_fn(pairs)
        reranked = [
            ScoredChunk(chunk=sc.chunk, score=float(score), retriever=RetrieverKind.RERANKED)
            for sc, score in zip(scored_chunks, scores, strict=True)
        ]
        reranked.sort(key=lambda s: s.score, reverse=True)
        return reranked[:top_k]
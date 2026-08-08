"""Ranking-quality evaluation for the reranker: MRR@k and nDCG@k.

This is the *model-level* evaluation that proves the fine-tune did something. It
is pure ranking math (no torch), so it runs cheaply and is unit-testable. The
same function scores the base cross-encoder and the LoRA-tuned one; the delta
between them is the number that goes on the resume ("+X MRR@10 from a LoRA
reranker fine-tune") and that the RAGAS layer later traces through to faithfulness.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from verity.finetune.pairs import LabeledQuery
from verity.retrieval.base import Retriever
from verity.retrieval.rerank import CrossEncoderReranker


def mrr_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    for rank, cid in enumerate(ranked_ids[:k], start=1):
        if cid in relevant:
            return 1.0 / rank
    return 0.0


def _dcg(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    return sum(
        (1.0 if cid in relevant else 0.0) / math.log2(rank + 1)
        for rank, cid in enumerate(ranked_ids[:k], start=1)
    )


def ndcg_at_k(ranked_ids: list[str], relevant: set[str], k: int) -> float:
    ideal_hits = min(k, len(relevant))
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    if idcg == 0.0:
        return 0.0
    return _dcg(ranked_ids, relevant, k) / idcg


def _mean(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / len(values) if values else 0.0


@dataclass
class RerankMetrics:
    mrr: float
    ndcg: float
    k: int
    n_queries: int


def evaluate_reranker(
    labels: list[LabeledQuery],
    retriever: Retriever,
    reranker: CrossEncoderReranker | None,
    k: int = 10,
    candidate_k: int = 50,
) -> RerankMetrics:
    """Score a reranker over the gold set. Pass reranker=None to measure the raw
    retriever as the baseline (the 'before' in a before/after comparison)."""
    mrrs: list[float] = []
    ndcgs: list[float] = []
    for lq in labels:
        candidates = retriever.retrieve(lq.query, top_k=candidate_k)
        if reranker is not None:
            ranked = reranker.rerank(lq.query, candidates, top_k=k)
        else:
            ranked = candidates[:k]
        ranked_ids = [sc.chunk.id for sc in ranked]
        relevant = set(lq.positive_chunk_ids)
        mrrs.append(mrr_at_k(ranked_ids, relevant, k))
        ndcgs.append(ndcg_at_k(ranked_ids, relevant, k))
    return RerankMetrics(mrr=_mean(mrrs), ndcg=_mean(ndcgs), k=k, n_queries=len(labels))


def compare(
    labels: list[LabeledQuery],
    retriever: Retriever,
    base_reranker: CrossEncoderReranker | None,
    tuned_reranker: CrossEncoderReranker,
    k: int = 10,
    candidate_k: int = 50,
) -> dict[str, RerankMetrics]:
    return {
        "before": evaluate_reranker(labels, retriever, base_reranker, k, candidate_k),
        "after": evaluate_reranker(labels, retriever, tuned_reranker, k, candidate_k),
    }
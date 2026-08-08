"""Custom, deterministic evaluation metrics — no LLM judge required.

Two families:
  - retrieval quality (precision / recall / F1 / nDCG @ k) against a gold set,
    computed with scikit-learn so the numbers are standard and defensible;
  - system performance (latency percentiles, tokens, cost, citation behaviour)
    aggregated from the RAGResponse objects the pipeline already produces.

These run without any API call, so they anchor the eval suite: RAGAS adds
LLM-judged semantic scores on top, but the retrieval and performance story is
fully reproducible offline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import f1_score, ndcg_score, precision_score, recall_score

from verity.domain.models import RAGResponse


@dataclass
class RetrievalScores:
    precision: float
    recall: float
    f1: float
    ndcg: float
    k: int


def retrieval_metrics(
    retrieved: list[tuple[str, float]], relevant: set[str], k: int
) -> RetrievalScores:
    """retrieved: (chunk_id, score) in ranked order. relevant: gold chunk ids."""
    top_k_ids = {cid for cid, _ in retrieved[:k]}
    universe = list({cid for cid, _ in retrieved} | relevant)
    index = {cid: i for i, cid in enumerate(universe)}

    y_true = np.zeros(len(universe))
    y_pred = np.zeros(len(universe))
    y_score = np.zeros(len(universe))
    for cid in relevant:
        y_true[index[cid]] = 1.0
    for cid in top_k_ids:
        y_pred[index[cid]] = 1.0
    for cid, score in retrieved:
        y_score[index[cid]] = score

    precision = float(precision_score(y_true, y_pred, zero_division=0))
    recall = float(recall_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))

    # ndcg_score needs >= 2 documents and at least one relevant item.
    if len(universe) >= 2 and y_true.sum() > 0:
        ndcg = float(ndcg_score(y_true.reshape(1, -1), y_score.reshape(1, -1), k=k))
    else:
        ndcg = float(y_true.sum() > 0 and any(cid in relevant for cid, _ in retrieved[:k]))
    return RetrievalScores(precision=precision, recall=recall, f1=f1, ndcg=ndcg, k=k)


@dataclass
class PerformanceScores:
    n: int
    mean_total_ms: float
    p50_total_ms: float
    p95_total_ms: float
    mean_retrieval_ms: float
    mean_rerank_ms: float
    mean_generation_ms: float
    mean_prompt_tokens: float
    mean_completion_tokens: float
    total_cost_usd: float
    mean_citations: float
    refusal_rate: float


def aggregate_performance(responses: list[RAGResponse]) -> PerformanceScores:
    if not responses:
        return PerformanceScores(0, *([0.0] * 10), 0.0)
    totals = np.array([r.timings.total_ms for r in responses])
    return PerformanceScores(
        n=len(responses),
        mean_total_ms=float(totals.mean()),
        p50_total_ms=float(np.percentile(totals, 50)),
        p95_total_ms=float(np.percentile(totals, 95)),
        mean_retrieval_ms=float(np.mean([r.timings.retrieval_ms for r in responses])),
        mean_rerank_ms=float(np.mean([r.timings.rerank_ms for r in responses])),
        mean_generation_ms=float(np.mean([r.timings.generation_ms for r in responses])),
        mean_prompt_tokens=float(np.mean([r.usage.prompt_tokens for r in responses])),
        mean_completion_tokens=float(np.mean([r.usage.completion_tokens for r in responses])),
        total_cost_usd=float(sum(r.usage.cost_usd for r in responses)),
        mean_citations=float(np.mean([len(r.citations) for r in responses])),
        # Proxy: an answer with no surviving citation is treated as a refusal /
        # ungrounded answer. Documented as a proxy, not a semantic judgement.
        refusal_rate=float(np.mean([1.0 if not r.citations else 0.0 for r in responses])),
    )
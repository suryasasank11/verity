"""Evaluation runner: drive a set of queries through the pipeline, score each,
aggregate, and hand back a report object.

Depends on an answer_fn (query -> RAGResponse), not on the concrete pipeline, so
the whole suite is testable with a stub and the same runner can score the system
with and without the tuned reranker (run it twice, compare the reports — that is
the reranker-lift -> faithfulness-lift story).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

from verity.domain.models import RAGResponse
from verity.evaluation.custom_metrics import (
    PerformanceScores,
    RetrievalScores,
    aggregate_performance,
    retrieval_metrics,
)

AnswerFn = Callable[[str], RAGResponse]


@dataclass
class EvalCase:
    query: str
    relevant_chunk_ids: list[str] = field(default_factory=list)
    ground_truth_answer: str | None = None


@dataclass
class CaseResult:
    query: str
    answer: str
    n_contexts: int
    n_citations: int
    retrieval: RetrievalScores
    total_ms: float
    cost_usd: float


@dataclass
class EvalReport:
    rows: list[CaseResult]
    performance: PerformanceScores
    ragas: dict[str, float] | None = None


class EvalRunner:
    def __init__(self, answer_fn: AnswerFn, k: int = 5) -> None:
        self._answer_fn = answer_fn
        self._k = k

    def run(self, cases: list[EvalCase]) -> EvalReport:
        responses: list[RAGResponse] = []
        rows: list[CaseResult] = []
        for case in cases:
            response = self._answer_fn(case.query)
            responses.append(response)

            retrieved = [(sc.chunk.id, sc.score) for sc in response.contexts]
            if case.relevant_chunk_ids:
                retrieval = retrieval_metrics(retrieved, set(case.relevant_chunk_ids), self._k)
            else:
                retrieval = RetrievalScores(0.0, 0.0, 0.0, 0.0, self._k)

            rows.append(
                CaseResult(
                    query=case.query,
                    answer=response.answer,
                    n_contexts=len(response.contexts),
                    n_citations=len(response.citations),
                    retrieval=retrieval,
                    total_ms=response.timings.total_ms,
                    cost_usd=response.usage.cost_usd,
                )
            )
        return EvalReport(rows=rows, performance=aggregate_performance(responses))
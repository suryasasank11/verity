"""RAGAS adapter — LLM-judged semantic metrics, isolated behind one function.

RAGAS is powerful but heavy and API-volatile, and it needs an LLM + embeddings to
score faithfulness and answer relevance. Wrapping it here means the rest of the
eval suite never imports it, the dependency is optional, and swapping RAGAS
versions (or replacing it) touches exactly one file.

to_ragas_samples() is pure data-shaping and is unit-tested; run_ragas() requires
ragas installed and an LLM, so it executes on a machine with credentials.
"""

from __future__ import annotations

from verity.domain.models import RAGResponse


def to_ragas_samples(
    queries: list[str],
    responses: list[RAGResponse],
    references: list[str] | None = None,
) -> list[dict]:
    """Shape our objects into RAGAS's expected sample schema."""
    references = references or [""] * len(queries)
    samples = []
    for query, response, reference in zip(queries, responses, references, strict=True):
        samples.append(
            {
                "user_input": query,
                "response": response.answer,
                "retrieved_contexts": [sc.chunk.text for sc in response.contexts],
                "reference": reference or "",
            }
        )
    return samples


def run_ragas(
    queries: list[str],
    responses: list[RAGResponse],
    references: list[str] | None = None,
    llm=None,
    embeddings=None,
) -> dict[str, float]:
    """Run RAGAS faithfulness / answer-relevance / context precision+recall.
    Requires `ragas` and a configured judge LLM + embeddings."""
    from ragas import EvaluationDataset, evaluate
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    dataset = EvaluationDataset.from_list(to_ragas_samples(queries, responses, references))
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=llm,
        embeddings=embeddings,
    )
    return result.to_pandas().mean(numeric_only=True).to_dict()
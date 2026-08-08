"""Mining training pairs for the reranker — the data-engineering half of the fine-tune.

Cross-encoders learn from (query, passage, label) triples. Positives come from a
small hand-built gold set (data/labels/*.jsonl). Negatives are *hard*: they are
the passages the current retriever ranks highly for the query but that are NOT
labeled relevant. Hard negatives are what teach the reranker to separate
"looks relevant" from "is relevant" — random negatives are too easy to be useful.

This module is pure Python (no torch), so pair mining can run anywhere and is
unit-testable with a stub retriever.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from verity.domain.models import Chunk
from verity.retrieval.base import Retriever


class LabeledQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(min_length=1)
    positive_chunk_ids: list[str] = Field(min_length=1)


class TrainingExample(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str
    passage: str
    label: float  # 1.0 relevant, 0.0 hard negative


def load_labels(path: str | Path) -> list[LabeledQuery]:
    """Read a JSONL gold set: one {"query", "positive_chunk_ids"} object per line."""
    labels: list[LabeledQuery] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            labels.append(LabeledQuery.model_validate_json(line))
    return labels


def build_training_examples(
    labels: list[LabeledQuery],
    chunks_by_id: dict[str, Chunk],
    retriever: Retriever,
    n_negatives: int = 4,
    candidate_k: int = 50,
) -> list[TrainingExample]:
    examples: list[TrainingExample] = []
    for lq in labels:
        positive_ids = set(lq.positive_chunk_ids)

        for cid in lq.positive_chunk_ids:
            chunk = chunks_by_id.get(cid)
            if chunk is not None:
                examples.append(TrainingExample(query=lq.query, passage=chunk.text, label=1.0))

        # Hard negatives: top retriever hits that are not labeled relevant.
        mined = 0
        for scored in retriever.retrieve(lq.query, top_k=candidate_k):
            if mined >= n_negatives:
                break
            if scored.chunk.id in positive_ids:
                continue
            examples.append(
                TrainingExample(query=lq.query, passage=scored.chunk.text, label=0.0)
            )
            mined += 1
    return examples


def save_examples(examples: list[TrainingExample], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex.model_dump()) + "\n")
"""torch Dataset for reranker fine-tuning.

Tokenizes each (query, passage) pair as a cross-encoder input (the two texts go
in together, separated by [SEP]) and carries the float label for the pointwise
BCE objective. This module imports torch at the top on purpose: it belongs to the
training path, which legitimately requires the heavy stack. Nothing on the
serving path imports it.
"""

from __future__ import annotations

import torch
from torch.utils.data import Dataset

from verity.finetune.pairs import TrainingExample


class RerankerDataset(Dataset):
    def __init__(self, examples: list[TrainingExample], tokenizer, max_length: int = 256) -> None:
        self._examples = examples
        self._tokenizer = tokenizer
        self._max_length = max_length

    def __len__(self) -> int:
        return len(self._examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        ex = self._examples[index]
        encoded = self._tokenizer(
            ex.query,
            ex.passage,
            truncation=True,
            max_length=self._max_length,
            padding="max_length",
        )
        return {
            "input_ids": torch.tensor(encoded["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(encoded["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(ex.label, dtype=torch.float),
        }
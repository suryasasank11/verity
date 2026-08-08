"""LoRA fine-tuning of the cross-encoder reranker.

PEFT/LoRA freezes the base cross-encoder and trains small low-rank adapters on
the attention projections, so the trainable parameter count is a tiny fraction of
the full model — fast, cheap, and the adapter is a few MB to ship. The objective
is pointwise BCE over (query, passage) with label 1 for relevant, 0 for hard
negative. The loop is hand-written torch (not the HF Trainer) so the training
mechanics are explicit and defensible.

Imports the heavy stack at module top by design; this file is only touched when
you actually fine-tune.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from verity.finetune.dataset import RerankerDataset
from verity.finetune.pairs import TrainingExample


@dataclass
class TrainConfig:
    base_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    output_dir: str = "artifacts/reranker-lora"
    epochs: int = 3
    lr: float = 2e-4
    batch_size: int = 16
    max_length: int = 256
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.1
    target_modules: list[str] = field(default_factory=lambda: ["query", "value"])


def build_lora_model(cfg: TrainConfig):
    """Load the base cross-encoder and wrap it with LoRA adapters."""
    from peft import LoraConfig, TaskType, get_peft_model

    model = AutoModelForSequenceClassification.from_pretrained(cfg.base_model, num_labels=1)
    lora = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=cfg.target_modules,
    )
    return get_peft_model(model, lora)


def train_reranker(examples: list[TrainingExample], cfg: TrainConfig | None = None) -> str:
    cfg = cfg or TrainConfig()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    model = build_lora_model(cfg).to(device)

    dataset = RerankerDataset(examples, tokenizer, max_length=cfg.max_length)
    loader = DataLoader(dataset, batch_size=cfg.batch_size, shuffle=True)

    # Only the LoRA adapter params require grad; the base model is frozen.
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    model.train()
    for epoch in range(cfg.epochs):
        running = 0.0
        for batch in loader:
            optimizer.zero_grad()
            logits = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
            ).logits.squeeze(-1)
            loss = loss_fn(logits, batch["labels"].to(device))
            loss.backward()
            optimizer.step()
            running += loss.item()
        print(f"epoch {epoch + 1}/{cfg.epochs}  loss={running / max(len(loader), 1):.4f}")

    out = Path(cfg.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return str(out)


def count_trainable(model) -> tuple[int, int]:
    """(trainable, total) parameter counts — used to report the LoRA saving."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total
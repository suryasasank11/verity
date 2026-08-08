"""Load base + LoRA adapter correctly, run before/after eval."""
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel

from verity.api.dependencies import build_components
from verity.finetune.pairs import load_labels
from verity.finetune.train_reranker import TrainConfig
from verity.finetune.eval_reranker import evaluate_reranker
from verity.retrieval.rerank import CrossEncoderReranker

cfg = TrainConfig()
c = build_components()
labels = load_labels("data/labels/gold.jsonl")

# --- base reranker ---
base = CrossEncoderReranker(cfg.base_model)

# --- tuned reranker: base model + LoRA adapter, wrapped in a score_fn ---
tok = AutoTokenizer.from_pretrained(cfg.base_model)
model = AutoModelForSequenceClassification.from_pretrained(cfg.base_model, num_labels=1)
model = PeftModel.from_pretrained(model, cfg.output_dir)
model.eval()

def tuned_score_fn(pairs):
    scores = []
    with torch.no_grad():
        for q, passage in pairs:
            enc = tok(q, passage, truncation=True, max_length=256, return_tensors="pt")
            scores.append(model(**enc).logits.squeeze().item())
    return scores

tuned = CrossEncoderReranker(cfg.base_model, score_fn=tuned_score_fn)

# --- before / after ---
before = evaluate_reranker(labels, c.retriever, base,  k=5, candidate_k=20)
after  = evaluate_reranker(labels, c.retriever, tuned, k=5, candidate_k=20)

print("\n===========  RERANKER: BEFORE vs AFTER  ===========")
print(f"  MRR@5   before={before.mrr:.3f}   after={after.mrr:.3f}   delta={after.mrr-before.mrr:+.3f}")
print(f"  nDCG@5  before={before.ndcg:.3f}   after={after.ndcg:.3f}   delta={after.ndcg-before.ndcg:+.3f}")
print(f"  queries={after.n_queries}")
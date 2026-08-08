"""End-to-end reranker fine-tune: mine pairs -> LoRA-train -> before/after eval.
Run with Qdrant up and the index populated."""
from verity.api.dependencies import build_components
from verity.finetune.pairs import load_labels, build_training_examples
from verity.finetune.train_reranker import train_reranker, TrainConfig
from verity.finetune.eval_reranker import compare
from verity.retrieval.rerank import CrossEncoderReranker

# 1. Load gold + build a chunk lookup from the live index
c = build_components()
labels = load_labels("data/labels/gold.jsonl")
chunks_by_id = {ch.id: ch for ch in c.store.scroll_chunks()}
print(f"loaded {len(labels)} labeled queries, {len(chunks_by_id)} chunks in index")

# 2. Mine training pairs (positives from gold, hard negatives from the retriever)
examples = build_training_examples(
    labels, chunks_by_id, c.retriever, n_negatives=4, candidate_k=50
)
pos = sum(1 for e in examples if e.label == 1.0)
neg = sum(1 for e in examples if e.label == 0.0)
print(f"mined {len(examples)} training examples  ({pos} positives, {neg} hard negatives)")

# 3. LoRA fine-tune (small data -> a few more epochs helps)
cfg = TrainConfig(epochs=6, batch_size=8, output_dir="artifacts/reranker-lora")
print("\ntraining...")
adapter_path = train_reranker(examples, cfg)
print(f"adapter saved to {adapter_path}")

# 4. Before/after eval on the SAME gold set
base = CrossEncoderReranker(cfg.base_model)                 # base cross-encoder
"""Show what the eval pipeline actually retrieves + whether the gold id is there."""
from verity.api.dependencies import build_components
from verity.finetune.pairs import load_labels

c = build_components()
labels = load_labels("data/labels/gold.jsonl")
targets = {"What is RAG and why do LLMs need it?", "What is RLHF?",
           "What are the three fundamental limits of LLMs?"}

for lq in labels:
    if lq.query not in targets:
        continue
    resp = c.pipeline.answer(lq.query)
    retrieved_ids = [sc.chunk.id for sc in resp.contexts]
    print("\nQUERY:", lq.query)
    print("  gold:", lq.positive_chunk_ids)
    print("  pipeline returned:", retrieved_ids)
    print("  gold in results?:", any(g in retrieved_ids for g in lq.positive_chunk_ids))
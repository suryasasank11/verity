"""Check if the gold chunk is in the pre-rerank candidate pool."""
from verity.api.dependencies import build_components
from verity.finetune.pairs import load_labels

c = build_components()
labels = load_labels("data/labels/gold.jsonl")
targets = {"What is RAG and why do LLMs need it?", "What is RLHF?",
           "What are the three fundamental limits of LLMs?"}

for lq in labels:
    if lq.query not in targets:
        continue
    gold = lq.positive_chunk_ids[0]
    # the raw hybrid candidate pool, before reranking
    pool = [sc.chunk.id for sc in c.retriever.retrieve(lq.query, top_k=20)]
    print("\nQUERY:", lq.query)
    print("  gold:", gold)
    print("  in top-20 candidate pool?:", gold in pool)
    if gold in pool:
        print("  rank in pool:", pool.index(gold) + 1)
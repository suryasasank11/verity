"""Print candidate chunks (id + snippet) per question, to hand-build gold.jsonl."""
from verity.api.dependencies import build_components

QUESTIONS = [
    "What is pre-training and how is it done?",
    "What is fine-tuning a language model?",
    "What is instruction fine-tuning?",
    "What is LoRA and how does it reduce trainable parameters?",
    "What is PEFT (parameter-efficient fine-tuning)?",
    "What is quantization and what are FP16, BF16, and INT8?",
    "What is catastrophic forgetting?",
    "What is prompt engineering?",
    "What is in-context learning / few-shot prompting?",
    "What is chain-of-thought prompting?",
    "What is the generative AI project lifecycle?",
    "What are scaling laws and the Chinchilla result?",
    "What is a context window?",
    "What is a token and tokenization?",
    "What is an embedding?",
    "What is cosine similarity used for in retrieval?",
    "What is chunking and why is it needed?",
    "What is a vector database?",
    "What is semantic search?",
    "How does the retrieval step in RAG work?",
    "What is hallucination in LLMs?",
    "What is a reward model in RLHF?",
    "What is PPO used for in RLHF?",
    "What is a knowledge cutoff?",
    "What is an agent in the context of LLMs?",
]

c = build_components()
for q in QUESTIONS:
    print("\n" + "=" * 90)
    print("QUERY:", q)
    for i, h in enumerate(c.retriever.retrieve(q, top_k=6), start=1):
        snippet = h.chunk.text[:100].replace("\n", " ")
        print(f"  [{i}] {h.chunk.id}  | {snippet}")
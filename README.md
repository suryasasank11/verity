# Verity

**A production-shaped Retrieval-Augmented Generation service built around one thesis:
retrieval is the easy part — making answers _trustworthy and measurable_ is the engineering.**

Verity pairs a hybrid retrieval + reranking pipeline with grounded, cited generation and
a first-class evaluation layer. Citations are verified against the source, retrieval
quality is measured with standard IR metrics, and — the point of the project — the
evaluation harness is used to actually diagnose the system, not just decorate it.

---

## What the evaluation harness found (the real result)

Running the eval over a hand-built 33-query gold set surfaced a concrete, measurable
finding: **the base cross-encoder reranker (`ms-marco-MiniLM`, trained on web-search
relevance) demotes domain-relevant chunks out of the top 5 on this corpus.**

| Configuration | Mean recall@5 | Mean nDCG@5 | Queries with 0 recall |
|---|---|---|---|
| Reranker **off** | **1.00** | **0.69** | **0 / 8** |
| Reranker **on** (base) | 0.63 | 0.32 | 3 / 8 |

This is the whole argument for the project: a working RAG demo takes an hour; catching a
reranker silently hurting relevance on your domain takes an evaluation layer. The
LoRA fine-tuning pipeline (below) is built to address exactly this domain mismatch.

---

## Skills demonstrated

Each skill is mapped to where it lives in the code, and worded to say *how* it's shown
(authored vs. applied vs. articulated).

| Skill | How it shows up | Where |
|---|---|---|
| **RAG (end to end)** | ingest → retrieve → rerank → generate → validate | project-wide |
| **Prompt engineering** | grounding/refusal rules, citation instructions, JSON structured output | `generation/prompts.py` |
| **Evaluation (system + retrieval)** | precision/recall/F1/nDCG (sklearn) + latency/token/cost; RAGAS adapter | `evaluation/` |
| **PyTorch (authored)** | hand-written LoRA training loop (forward → BCE → backward → step) | `finetune/train_reranker.py` |
| **LoRA / PEFT fine-tuning** | LoRA adapters on the cross-encoder; hard-negative mining for training data | `finetune/` |
| **Hybrid retrieval / vector search** | dense (Qdrant) + sparse (BM25) fused with Reciprocal Rank Fusion | `retrieval/` |
| **Embeddings** | SentenceTransformers (bge) behind a modular provider interface | `embeddings/` |
| **LangChain (scoped)** | used **only** for the recursive text splitter — not for retrieval or generation | `ingestion/chunking.py` |
| **Backend / API** | FastAPI service with a clean, injectable composition root | `api/` |
| **MLOps / DevOps** | Docker + Compose, GitHub Actions CI (ruff + offline pytest), typed config | repo root |

**Honest scope note.** This project demonstrates the LLM-application, retrieval, and
fine-tuning cluster. It does not cover RLHF, GNNs, or vision (CNN/Bi-LSTM/YOLO) — those
belong to separate projects and are not claimed here.

---

## Architecture

```
FastAPI (api/) → RAGPipeline (generation/):
    retrieve → rerank → generate → VALIDATE citations
      │             │              │
 Hybrid          Cross-encoder   LLM provider
 (dense+BM25,     reranker        (OpenAI / Ollama,
  RRF)            (+ LoRA)         modular)
      │
 Qdrant  ◄── embeddings (SentenceTransformers / OpenAI)
      ▲
 Ingestion: load (pdf/md/txt) → clean/dedup → chunk (recursive/semantic)

 Evaluation: sklearn retrieval/perf metrics (+ RAGAS) → CSV + HTML
 Fine-tune:  mine hard negatives → LoRA-train reranker → MRR/nDCG before/after
```

A function-by-function walkthrough of every flow is in `docs/PIPELINE.md`.

---

## Tech stack

Python 3.12 · FastAPI · Pydantic · Qdrant · SentenceTransformers · rank-bm25 ·
LangChain (recursive splitter only) · OpenAI / Ollama (modular) · PyTorch · PEFT/LoRA ·
Transformers · scikit-learn · RAGAS · Docker · GitHub Actions.

Every dependency is scoped: one vector store, one orchestration touchpoint, one metrics
story. The fine-tune and eval stacks load only for those workflows, not for serving.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate            # PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
cp .env.example .env                 # set the embedding/LLM/qdrant config
```

Run it (Qdrant first, then the API):

```bash
docker run -p 6333:6333 -v qdrant_storage:/qdrant/storage qdrant/qdrant
python scripts/ingest.py data/raw
uvicorn verity.api.main:app --reload --port 8001
```

- Interactive docs: `http://localhost:8001/docs`
- `GET /search?q=...` — retrieval only (no LLM).
- `POST /query` — grounded, cited answer.

For free local answers, point the LLM at Ollama (`RAG_LLM__MODEL=llama3.2:3b` and a
`base_url` in `generation/openai_llm.py`). For OpenAI, set a real key.

---

## Evaluate

```bash
python scripts/run_eval.py data/labels/gold.jsonl   # → artifacts/eval/report.{csv,html}
```

Gold set is JSONL: `{"query": "...", "positive_chunk_ids": ["chunk_..."]}` per line.

---

## Fine-tune the reranker

```bash
python scripts/finetune_reranker.py   # mine hard negatives → LoRA-train → save adapter
```

Trains LoRA adapters on the cross-encoder against the in-domain gold pairs and reports
MRR/nDCG before vs. after. (Cross-encoder fine-tuning needs a few hundred+ labeled pairs
to move ranking metrics; the harness is built to measure that lift as the gold set grows.)

---

## API reference

`GET /health` · `GET /metrics` · `POST /query` · `GET /search` · `POST /upload`
· `GET /documents` · `POST /evaluate`

---

## Testing & CI

```bash
ruff check . && pytest -q     # fully offline: stub embedder/LLM, in-memory Qdrant
```

Components are injected at the composition root, so the full API is tested with no Qdrant
server and no API key. GitHub Actions runs the same gates on every push.

---

## Known boundaries

- PDF loading skips pages with no extractable text (no OCR).
- The grounded/cited path is non-streaming by design (a citation can't be validated
  against a half-emitted stream).
- BM25 is an in-memory index rebuilt from the store at startup / after uploads.

---

## License

MIT.
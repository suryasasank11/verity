"""The RAG pipeline: query -> retrieve -> (rerank) -> generate -> RAGResponse.

This is where the pieces compose and where trust is enforced. Two things make
the output defensible rather than a demo:

  1. Citations are validated, not trusted. A citation survives only if its
     chunk_id was actually retrieved AND its quote appears verbatim in that
     chunk. The model cannot cite something it wasn't given, and cannot
     paraphrase a quote and pass it off as verbatim.

  2. Every stage is timed and every token is counted, so the RAGResponse carries
     its own latency breakdown and cost — the raw material the eval layer scores.

The grounded/cited path is non-streaming by design: you cannot validate a
citation against a half-emitted token stream. Streaming belongs to a plain-text
endpoint, not to the verified path.
"""

from __future__ import annotations

import json
import time

from verity.config import Settings, get_settings
from verity.domain.models import Citation, RAGResponse, ScoredChunk, Timings, Usage
from verity.generation.base import LLMProvider, Message
from verity.generation.prompts import build_messages
from verity.retrieval.base import Retriever
from verity.retrieval.rerank import CrossEncoderReranker


class RAGPipeline:
    def __init__(
        self,
        retriever: Retriever,
        llm: LLMProvider,
        settings: Settings | None = None,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self._retriever = retriever
        self._llm = llm
        self._settings = settings or get_settings()
        self._reranker = reranker

    def answer(self, query: str, *, history: list[Message] | None = None) -> RAGResponse:
        cfg = self._settings.retrieval
        rerank_active = bool(self._reranker) and cfg.use_reranker

        t0 = time.perf_counter()
        first_k = cfg.candidate_k if rerank_active else cfg.top_k
        contexts = self._retriever.retrieve(query, top_k=first_k)
        retrieval_ms = (time.perf_counter() - t0) * 1000

        rerank_ms = 0.0
        if rerank_active and contexts:
            t0 = time.perf_counter()
            contexts = self._reranker.rerank(query, contexts, top_k=cfg.top_k)
            rerank_ms = (time.perf_counter() - t0) * 1000
        else:
            contexts = contexts[: cfg.top_k]

        messages = build_messages(query, contexts, history)
        t0 = time.perf_counter()
        completion = self._llm.complete(
            messages,
            json_mode=True,
            temperature=self._settings.llm.temperature,
            max_tokens=self._settings.llm.max_tokens,
        )
        generation_ms = (time.perf_counter() - t0) * 1000

        answer, citations = self._parse_and_ground(completion.text, contexts)
        return RAGResponse(
            query=query,
            answer=answer,
            citations=citations,
            contexts=contexts,
            usage=self._usage(completion.prompt_tokens, completion.completion_tokens),
            timings=Timings(
                retrieval_ms=retrieval_ms,
                rerank_ms=rerank_ms,
                generation_ms=generation_ms,
            ),
        )

    def _parse_and_ground(
        self, raw: str, contexts: list[ScoredChunk]
    ) -> tuple[str, list[Citation]]:
        chunk_by_id = {sc.chunk.id: sc.chunk for sc in contexts}
        try:
            data = json.loads(raw)
        except (json.JSONDecodeError, TypeError):
            # Model didn't return JSON; keep the text, claim no citations.
            return raw.strip(), []

        answer = str(data.get("answer", "")).strip()
        citations: list[Citation] = []
        for item in data.get("citations") or []:
            chunk_id = item.get("chunk_id")
            quote = (item.get("quote") or "").strip()
            chunk = chunk_by_id.get(chunk_id)
            if chunk is None or not quote:
                continue  # cited a chunk we never retrieved, or gave no quote
            if quote.lower() not in chunk.text.lower():
                continue  # not verbatim -> reject the citation
            citations.append(
                Citation(chunk_id=chunk_id, source=chunk.metadata.source, quote=quote)
            )
        return answer, citations

    def _usage(self, prompt_tokens: int, completion_tokens: int) -> Usage:
        llm = self._settings.llm
        cost = (
            prompt_tokens / 1_000_000 * llm.input_cost_per_1m
            + completion_tokens / 1_000_000 * llm.output_cost_per_1m
        )
        return Usage(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, cost_usd=cost
        )
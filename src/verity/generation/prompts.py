"""Prompt construction for grounded, cited answers.

The system prompt does the hallucination-reduction work: answer only from
context, refuse when the context is insufficient, and cite verbatim. The pinned
JSON shape is what lets the pipeline parse citations back out and verify them.
"""

from __future__ import annotations

from verity.domain.models import ScoredChunk
from verity.generation.base import Message

SYSTEM_PROMPT = (
    "You are a precise assistant that answers strictly from the provided context.\n"
    "Rules:\n"
    "- Use ONLY the context passages below. Do not rely on outside knowledge.\n"
    "- If the answer is not contained in the context, say you don't know.\n"
    "- Support the answer with citations to the passage ids the facts came from.\n"
    "- Every quote must be copied verbatim from the cited passage.\n\n"
    "Respond with a JSON object of exactly this shape:\n"
    '{"answer": "<your answer>", '
    '"citations": [{"chunk_id": "<passage id>", "quote": "<verbatim span>"}]}'
)


def format_contexts(contexts: list[ScoredChunk]) -> str:
    blocks = [
        f"[{sc.chunk.id}] (source: {sc.chunk.metadata.source})\n{sc.chunk.text}"
        for sc in contexts
    ]
    return "\n\n".join(blocks)


def build_messages(
    query: str,
    contexts: list[ScoredChunk],
    history: list[Message] | None = None,
) -> list[Message]:
    messages = [Message(role="system", content=SYSTEM_PROMPT)]
    if history:
        messages.extend(history)
    context_block = format_contexts(contexts) if contexts else "(no context retrieved)"
    messages.append(
        Message(role="user", content=f"Context passages:\n\n{context_block}\n\nQuestion: {query}")
    )
    return messages
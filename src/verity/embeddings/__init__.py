"""Embedder factory: return the provider selected in settings.

Import lives here, not at module top, so `import verity.embeddings` doesn't drag
in torch or the openai SDK — only the chosen provider's dependency is loaded.
"""

from __future__ import annotations

from verity.config import Settings, get_settings
from verity.embeddings.base import EmbeddingProvider


def get_embedder(settings: Settings | None = None) -> EmbeddingProvider:
    settings = settings or get_settings()
    cfg = settings.embedding

    if cfg.provider == "openai":
        from verity.embeddings.openai import OpenAIEmbedder

        return OpenAIEmbedder(model=cfg.model, dim=cfg.dim, api_key=settings.llm.api_key)

    from verity.embeddings.sentence_transformers import SentenceTransformersEmbedder

    return SentenceTransformersEmbedder(
        model=cfg.model, dim=cfg.dim, batch_size=cfg.batch_size
    )
"""LLM factory: return the provider selected in settings."""

from __future__ import annotations

from verity.config import Settings, get_settings
from verity.generation.base import LLMProvider


def get_llm(settings: Settings | None = None) -> LLMProvider:
    settings = settings or get_settings()
    from verity.generation.openai_llm import OpenAILLM

    return OpenAILLM(model=settings.llm.model, api_key=settings.llm.api_key)
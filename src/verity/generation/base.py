"""The LLM provider contract.

Deliberately generic: messages in, text out, with optional JSON mode and token
usage. It knows nothing about RAG, citations, or grounding — that logic lives in
the pipeline. This is what makes the provider swappable: any model that can take
chat messages and return text satisfies it.
"""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    model_config = ConfigDict(extra="forbid")
    role: str
    content: str


class Completion(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)


class LLMProvider(Protocol):
    def complete(
        self,
        messages: list[Message],
        *,
        json_mode: bool = False,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Completion:
        ...
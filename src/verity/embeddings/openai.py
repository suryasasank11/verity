"""Embeddings via the OpenAI API (e.g. text-embedding-3-small, dim 1536).

Client construction is lazy so this module imports without the openai SDK
configured, and selecting the local provider never touches OpenAI. If api_key
is None the SDK falls back to the OPENAI_API_KEY environment variable.
"""

from __future__ import annotations


class OpenAIEmbedder:
    def __init__(self, model: str, dim: int, api_key: str | None = None) -> None:
        self._model = model
        self._dim = dim
        self._api_key = api_key
        self._client = None  # lazy

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        client = self._ensure_client()
        response = client.embeddings.create(model=self._model, input=texts)
        # Preserve input order (the API returns items with an index field).
        ordered = sorted(response.data, key=lambda d: d.index)
        return [item.embedding for item in ordered]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([text])[0]
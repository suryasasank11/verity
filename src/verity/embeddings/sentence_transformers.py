"""Local embeddings via SentenceTransformers (default: BAAI/bge-small-en-v1.5).

The model is loaded lazily on first use, not at import or construction. That
keeps this module importable in CI without downloading a model, and means
choosing the OpenAI provider never imports torch. Vectors are L2-normalized so
the vector store can use plain cosine/dot similarity.
"""

from __future__ import annotations


class SentenceTransformersEmbedder:
    # bge/e5 models retrieve better when the *query* carries an instruction
    # prefix while passages do not. Default is empty; set for those models.
    def __init__(
        self,
        model: str,
        dim: int,
        batch_size: int = 32,
        query_prefix: str = "",
    ) -> None:
        self._model_name = model
        self._dim = dim
        self._batch_size = batch_size
        self._query_prefix = query_prefix
        self._model = None  # lazy

    @property
    def dim(self) -> int:
        return self._dim

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self._model_name)
        return self._model

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        model = self._ensure_model()
        vectors = model.encode(
            texts,
            batch_size=self._batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        return [v.tolist() for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_texts([f"{self._query_prefix}{text}"])[0]
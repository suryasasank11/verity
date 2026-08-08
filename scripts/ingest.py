"""Build the vector index from a corpus directory.

Usage:  python scripts/ingest.py data/raw
"""

from __future__ import annotations

import sys

from verity.config import get_settings
from verity.embeddings import get_embedder
from verity.ingestion.chunking import chunk_documents
from verity.ingestion.cleaning import clean_and_dedup
from verity.ingestion.loaders import load_path
from verity.vectorstore.qdrant_store import QdrantVectorStore


def main(path: str) -> None:
    settings = get_settings()
    embedder = get_embedder(settings)
    store = QdrantVectorStore.from_server(
        settings.qdrant.host, settings.qdrant.port,
        settings.qdrant.collection, settings.embedding.dim,
    )
    store.ensure_collection()

    docs = clean_and_dedup(load_path(path))
    chunks = chunk_documents(docs)
    vectors = embedder.embed_texts([c.text for c in chunks])
    written = store.upsert(chunks, vectors)
    print(f"ingested {len(docs)} documents -> {written} chunks "
          f"into collection '{settings.qdrant.collection}'")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/raw")
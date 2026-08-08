"""Cleaning and deduplication, applied between loading and chunking.

Normalization matters because PDF extraction is noisy: soft hyphens split words
across line breaks, whitespace is irregular, and unicode arrives in
inconsistent forms. Dedup keys on the content-addressed Document.id, so two
ingests of the same cleaned text collapse to one — which is why cleaning must
run *before* dedup, not after.
"""

from __future__ import annotations

import re
import unicodedata

from verity.domain.models import Document

_INLINE_WS = re.compile(r"[ \t\f\v]+")
_EXTRA_NEWLINES = re.compile(r"\n{3,}")
_HYPHEN_LINEBREAK = re.compile(r"(\w)-\n(\w)")  # "atten-\ntion" -> "attention"


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _HYPHEN_LINEBREAK.sub(r"\1\2", text)
    text = _INLINE_WS.sub(" ", text)
    text = _EXTRA_NEWLINES.sub("\n\n", text)
    return text.strip()


def clean_document(doc: Document) -> Document | None:
    """Return a cleaned copy, or None if nothing survives cleaning."""
    cleaned = clean_text(doc.text)
    if not cleaned:
        return None
    return Document(text=cleaned, metadata=doc.metadata)


def clean_and_dedup(docs: list[Document]) -> list[Document]:
    """Clean every document, drop empties, and keep only the first occurrence
    of each content id. Order is preserved so downstream chunk indices stay
    stable across runs."""
    seen: set[str] = set()
    out: list[Document] = []
    for doc in docs:
        cleaned = clean_document(doc)
        if cleaned is None or cleaned.id in seen:
            continue
        seen.add(cleaned.id)
        out.append(cleaned)
    return out
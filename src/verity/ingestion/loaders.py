"""Document loaders: raw files on disk -> domain Documents.

PDF text is extracted with pypdf (page-accurate, minimal deps); markdown and
text are read with the stdlib. One Document is emitted per PDF page so that
page numbers survive into citations later. LangChain's contribution to
ingestion is the recursive splitter in chunking.py, not the loaders, because a
PDF-to-text loader is trivial and not worth a heavy dependency.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

from pypdf import PdfReader

from verity.domain.models import Document, DocumentMetadata

SUPPORTED_SUFFIXES = {".pdf", ".md", ".markdown", ".txt"}


def load_path(path: str | Path) -> list[Document]:
    """Load a single file or, if given a directory, every supported file under
    it (recursively). Unsupported files inside a directory are skipped; an
    unsupported file passed directly raises, so mistakes are loud."""
    p = Path(path)
    if p.is_dir():
        return list(_load_dir(p))
    return _load_file(p)


def _load_dir(root: Path) -> Iterator[Document]:
    for p in sorted(root.rglob("*")):
        if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES:
            yield from _load_file(p)


def _load_file(p: Path) -> list[Document]:
    suffix = p.suffix.lower()
    if suffix == ".pdf":
        return _load_pdf(p)
    if suffix in {".md", ".markdown", ".txt"}:
        return _load_text(p)
    raise ValueError(f"Unsupported file type {p.suffix!r}: {p}")


def _load_pdf(p: Path) -> list[Document]:
    reader = PdfReader(str(p))
    docs: list[Document] = []
    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if not text:
            continue  # Document requires non-empty text; skip blank/scanned pages.
        docs.append(
            Document(
                text=text,
                metadata=DocumentMetadata(source=str(p), title=p.stem, page=page_index),
            )
        )
    return docs


def _load_text(p: Path) -> list[Document]:
    text = p.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []
    return [Document(text=text, metadata=DocumentMetadata(source=str(p), title=p.stem))]
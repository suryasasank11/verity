"""Offline unit tests for the non-API layers."""
from verity.domain.models import Chunk, DocumentMetadata, Document
from verity.ingestion.cleaning import clean_and_dedup
from verity.finetune.eval_reranker import mrr_at_k, ndcg_at_k


def test_content_addressed_ids_stable():
    m = DocumentMetadata(source="x")
    a = Chunk(document_id="d", text="hello world", chunk_index=0, metadata=m)
    b = Chunk(document_id="d", text="hello world", chunk_index=0, metadata=m)
    assert a.id == b.id


def test_clean_and_dedup_collapses_duplicates():
    m = DocumentMetadata(source="x")
    docs = [Document(text="Same   text.", metadata=m), Document(text="Same text.", metadata=m)]
    assert len(clean_and_dedup(docs)) == 1


def test_ranking_metrics():
    assert mrr_at_k(["a", "b", "c"], {"b"}, 10) == 0.5
    assert abs(ndcg_at_k(["b"], {"b"}, 10) - 1.0) < 1e-9
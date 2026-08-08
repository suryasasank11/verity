def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["chunks"] == 3


def test_query_grounded(client):
    r = client.post("/query", json={"query": "how does attention work"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "Stub grounded answer."
    assert body["contexts"][0]["retriever"] == "reranked"
    assert "attention" in body["contexts"][0]["text"].lower()
    assert len(body["citations"]) == 1
    assert body["usage"]["total_tokens"] == 120


def test_search(client):
    r = client.get("/search", params={"q": "cross encoder reranking", "top_k": 2})
    assert r.status_code == 200
    hits = r.json()["hits"]
    assert hits and hits[0]["retriever"] == "hybrid"


def test_documents(client):
    r = client.get("/documents")
    sources = {d["source"]: d["chunks"] for d in r.json()}
    assert sources == {"a.md": 2, "b.md": 1}


def test_upload_grows_index(client):
    payload = b"Attention mechanisms scale with sequence length."
    files = {"file": ("note.txt", payload, "text/plain")}
    r = client.post("/upload", files=files)
    assert r.status_code == 200
    assert r.json()["total_chunks"] >= 4
    assert client.get("/health").json()["chunks"] >= 4


def test_evaluate(client):
    a_id = client._chunks[0].id
    r = client.post("/evaluate", json={
        "cases": [{"query": "how does attention work", "relevant_chunk_ids": [a_id]}],
        "k": 3,
    })
    assert r.status_code == 200
    body = r.json()
    assert body["n_queries"] == 1
    assert body["mean_recall"] == 1.0
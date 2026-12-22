from fastapi.testclient import TestClient

from app.main import create_app
from app.retrieval import HashingEmbeddings, InMemoryVectorIndex, KnowledgeService


def test_ingest_and_retrieve_api_returns_provenance_and_isolates_tenants() -> None:
    service = KnowledgeService(HashingEmbeddings(), InMemoryVectorIndex())
    client = TestClient(create_app(service))
    response = client.post("/documents", json={
        "document_id": "guide-1", "tenant_id": "team-a", "source_name": "guide.md",
        "content": "# Token limits\n\nA token bucket refills at a steady rate and allows bursts.",
    })
    assert response.status_code == 200
    assert response.json()["chunk_count"] == 1
    result = client.post("/retrieve", json={"tenant_id": "team-a", "query": "token bucket refill"})
    assert result.status_code == 200
    payload = result.json()
    assert payload["results"][0]["document_id"] == "guide-1"
    assert payload["results"][0]["source_name"] == "guide.md"
    assert "untrusted data" in payload["context"]
    hidden = client.post("/retrieve", json={"tenant_id": "team-b", "query": "token bucket refill"})
    assert hidden.json()["results"] == []


def test_reingesting_document_replaces_old_version() -> None:
    service = KnowledgeService(HashingEmbeddings(), InMemoryVectorIndex())
    first = service.ingest_text(content="First version about token limits.", source_name="guide.txt", tenant_id="a", document_id="doc")
    second = service.ingest_text(content="Second version about spend budgets.", source_name="guide.txt", tenant_id="a", document_id="doc")
    assert first["version"] != second["version"]
    results, _, _ = service.retrieve(query="spend budgets", tenant_id="a")
    assert results
    assert all(hit.chunk.document_version == second["version"] for hit in results)

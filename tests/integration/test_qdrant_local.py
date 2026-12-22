from __future__ import annotations

import pytest

pytest.importorskip("qdrant_client")

from app.core import Settings, create_knowledge_service


def test_qdrant_embedded_mode_survives_restart_and_rebuilds_bm25(tmp_path) -> None:
    storage = str(tmp_path / "qdrant")
    settings = Settings(
        backend="qdrant", qdrant_path=storage, qdrant_collection="chunks",
        embedding_backend="hashing", embedding_dimensions=32,
    )
    first_service = create_knowledge_service(settings)
    first_service.ingest_text(
        content="Token bucket refills at a steady rate.", source_name="limits.md",
        tenant_id="team-a", document_id="limits",
    )
    first_service.vector_index.client.close()

    reopened_service = create_knowledge_service(settings)
    results, _, _ = reopened_service.retrieve(query="token bucket refill", tenant_id="team-a")
    assert results
    assert results[0].chunk.document_id == "limits"

    reopened_service.ingest_text(
        content="Budget caps stop team spend.", source_name="budget.md",
        tenant_id="team-a", document_id="limits",
    )
    new_results, _, _ = reopened_service.retrieve(query="budget cap spend", tenant_id="team-a")
    assert new_results
    assert all(hit.chunk.text == "Budget caps stop team spend." for hit in new_results)
    reopened_service.vector_index.client.close()

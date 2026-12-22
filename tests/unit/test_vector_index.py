from app.ingestion import Chunk, Chunker, DocumentLoader
from app.retrieval import HashingEmbeddings, InMemoryVectorIndex


def test_hash_embeddings_are_normalized_and_repeatable() -> None:
    embedder = HashingEmbeddings(dimensions=64)
    first = embedder.embed(["Token bucket refill", "token bucket refill"])
    assert first[0] == first[1]
    assert abs(sum(value * value for value in first[0]) - 1.0) < 1e-9
    assert len(first[0]) == embedder.dimensions
    assert embedder.embed([]) == []


def test_in_memory_index_ranks_and_isolates_tenants(tmp_path) -> None:
    path = tmp_path / "guide.txt"
    path.write_text("Alpha bucket topic.", encoding="utf-8")
    alpha_doc = DocumentLoader().load(path, tenant_id="team-alpha").document
    beta_doc = DocumentLoader().load(path, tenant_id="team-beta").document
    alpha_chunk = Chunker().split(alpha_doc)[0]
    beta_chunk = Chunk(
        chunk_id="beta-chunk", document_id=beta_doc.document_id,
        document_version=beta_doc.version, ordinal=0, text="Different topic",
        start_char=0, end_char=15, section=None, source_name=beta_doc.source_name,
        tenant_id="team-beta",
    )
    embedder = HashingEmbeddings()
    index = InMemoryVectorIndex()
    index.upsert([alpha_chunk, beta_chunk], embedder.embed([alpha_chunk.text, beta_chunk.text]))
    hits = index.search(embedder.embed(["Alpha bucket topic"])[0], tenant_id="team-alpha")
    assert len(hits) == 1
    assert hits[0].chunk.chunk_id == alpha_chunk.chunk_id
    assert hits[0].score > 0.99
    assert index.search(embedder.embed(["Alpha bucket topic"])[0], tenant_id="team-gamma") == []


def test_index_rejects_bad_vector_batches_and_dimensions(tmp_path) -> None:
    path = tmp_path / "guide.txt"
    path.write_text("One chunk.", encoding="utf-8")
    chunk = Chunker().split(DocumentLoader().load(path).document)[0]
    index = InMemoryVectorIndex()
    try:
        index.upsert([chunk], [])
        assert False, "expected vector count validation"
    except ValueError as exc:
        assert "one vector" in str(exc)
    index.upsert([chunk], [[1.0, 0.0]])
    try:
        index.search([1.0], tenant_id="public")
        assert False, "expected dimension validation"
    except ValueError as exc:
        assert "dimension" in str(exc)

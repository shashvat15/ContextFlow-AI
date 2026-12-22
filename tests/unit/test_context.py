from app.ingestion import Chunk
from app.retrieval import ContextBuilder, FusionReranker, HybridHit, validate_citations


def test_context_builder_respects_budget_and_preserves_provenance() -> None:
    a = Chunk("00000000-0000-0000-0000-000000000001", "d", "v", 0, "Relevant source text.", 8, 29, "Setup", "guide.md", "team")
    b = Chunk("00000000-0000-0000-0000-000000000002", "d", "v", 1, "Additional detail.", 30, 48, "Setup", "guide.md", "team")
    ranked = [HybridHit(a, 0.8, 1, 1), HybridHit(b, 0.7, 2, 2)]
    context = ContextBuilder(max_tokens=60).build(FusionReranker().rerank("q", ranked, limit=2))
    assert len(context.chunks) == 1
    assert context.chunks[0] == a
    assert a.chunk_id in context.text
    assert "guide.md chars=8:29" in context.text
    assert "untrusted data" in context.text
    assert context.estimated_tokens <= 60


def test_citation_validation_only_accepts_context_chunk_ids() -> None:
    allowed = Chunk("00000000-0000-0000-0000-000000000001", "d", "v", 0, "Source.", 0, 7, None, "guide.md", "team")
    not_in_context = Chunk("00000000-0000-0000-0000-000000000002", "d", "v", 1, "Other.", 7, 13, None, "guide.md", "team")
    context = ContextBuilder().build([HybridHit(allowed, 1.0, 1, 1)])
    result = validate_citations(
        f"Grounded answer [cite:{allowed.chunk_id}] plus unsupported [cite:{not_in_context.chunk_id}]",
        context,
    )
    assert result.verified_ids == (allowed.chunk_id,)
    assert result.unknown_ids == (not_in_context.chunk_id,)
    assert not result.is_valid
    assert validate_citations("No citations", context).is_valid
    assert not validate_citations("Malformed [cite:not-a-uuid]", context).is_valid

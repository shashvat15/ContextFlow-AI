from app.ingestion import Chunk
from app.retrieval import BM25Retriever, HashingEmbeddings, HybridRetriever, InMemoryVectorIndex, SearchHit


def test_bm25_finds_exact_terms_and_filters_tenants() -> None:
    chunks = [
        Chunk("c1", "d1", "v1", 0, "Qdrant payload filtering protects tenant data.", 0, 45, None, "a.md", "alpha"),
        Chunk("c2", "d2", "v1", 0, "Redis token buckets enforce request limits.", 0, 41, None, "b.md", "alpha"),
        Chunk("c3", "d3", "v1", 0, "Qdrant vectors store embeddings.", 0, 32, None, "c.md", "beta"),
    ]
    results = BM25Retriever(chunks).search("Qdrant payload", tenant_id="alpha")
    assert [hit.chunk.chunk_id for hit in results] == ["c1"]
    assert BM25Retriever(chunks).search("qdrant", tenant_id="gamma") == []


class StubDenseIndex:
    def __init__(self, hits):
        self.hits = hits

    def search(self, vector, *, tenant_id, limit=5):
        return [hit for hit in self.hits if hit.chunk.tenant_id == tenant_id][:limit]


def test_reciprocal_rank_fusion_rewards_overlap_across_retrievers() -> None:
    dense_first = Chunk("dense-first", "d1", "v", 0, "first", 0, 5, None, "a.md", "team")
    shared = Chunk("shared", "d2", "v", 0, "rare phrase", 0, 11, None, "b.md", "team")
    dense_only = Chunk("dense-only", "d3", "v", 0, "vector neighbor", 0, 14, None, "c.md", "team")
    dense = StubDenseIndex([SearchHit(dense_first, 0.9), SearchHit(shared, 0.8), SearchHit(dense_only, 0.7)])
    lexical = BM25Retriever([dense_first, shared, dense_only])
    results = HybridRetriever(dense, lexical).search(
        "rare phrase", [1.0], tenant_id="team", limit=3, candidate_limit=3
    )
    assert results[0].chunk.chunk_id == "shared"
    assert results[0].dense_rank == 2
    assert results[0].lexical_rank == 1
    assert results[0].score > results[1].score

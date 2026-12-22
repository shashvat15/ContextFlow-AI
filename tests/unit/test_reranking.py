from app.ingestion import Chunk
from app.retrieval import CrossEncoderReranker, HybridHit


class FakeCrossEncoder:
    def predict(self, pairs):
        assert len(pairs) == 2
        return [0.2, 0.9]


def test_cross_encoder_reranker_sorts_pair_scores_and_keeps_retrieval_ranks() -> None:
    first = Chunk("c1", "d1", "v", 0, "first candidate", 0, 15, None, "a.md", "team")
    second = Chunk("c2", "d2", "v", 0, "second candidate", 0, 16, None, "b.md", "team")
    hits = [HybridHit(first, 0.8, 1, 2), HybridHit(second, 0.7, 2, 1)]
    ranked = CrossEncoderReranker(model=FakeCrossEncoder()).rerank("query", hits, limit=2)
    assert [item.chunk.chunk_id for item in ranked] == ["c2", "c1"]
    assert ranked[0].dense_rank == 2
    assert ranked[0].lexical_rank == 1
    assert ranked[0].score == 0.9

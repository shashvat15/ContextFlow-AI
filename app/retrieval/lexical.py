from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence

from app.ingestion.models import Chunk

from .vector_index import SearchHit

_TOKEN = re.compile(r"\w+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.casefold())


class BM25Retriever:
    """In-memory BM25 over a tenant-filtered chunk snapshot; rebuild after ingestion changes."""

    def __init__(self, chunks: Sequence[Chunk], *, k1: float = 1.5, b: float = 0.75):
        if k1 <= 0 or not 0 <= b <= 1:
            raise ValueError("BM25 requires k1 > 0 and b in [0, 1]")
        self.chunks = list(chunks)
        self.k1 = k1
        self.b = b
        self.tokens = [tokenize(chunk.text) for chunk in self.chunks]
        self.lengths = [len(tokens) for tokens in self.tokens]

    def search(self, query: str, *, tenant_id: str, limit: int = 5) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        query_terms = tokenize(query)
        if not query_terms:
            return []
        tenant_rows = [
            (chunk, tokens, length)
            for chunk, tokens, length in zip(self.chunks, self.tokens, self.lengths, strict=True)
            if chunk.tenant_id == tenant_id
        ]
        total = len(tenant_rows)
        if not total:
            return []
        tenant_df: Counter[str] = Counter()
        for _, tokens, _ in tenant_rows:
            tenant_df.update(set(tokens))
        tenant_average = sum(length for _, _, length in tenant_rows) / total
        scored = []
        for chunk, tokens, length in tenant_rows:
            frequencies = Counter(tokens)
            score = 0.0
            for term in query_terms:
                frequency = frequencies[term]
                if not frequency:
                    continue
                df = tenant_df[term]
                idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
                denominator = frequency + self.k1 * (1 - self.b + self.b * length / max(tenant_average, 1e-12))
                score += idf * frequency * (self.k1 + 1) / denominator
            if score > 0:
                scored.append(SearchHit(chunk, score))
        return sorted(scored, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]

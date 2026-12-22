from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from app.core import Settings, create_knowledge_service

_DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "evals" / "retrieval_golden.json"


def evaluate(
    dataset_path: Path = _DEFAULT_DATA,
    backend: str = "memory",
    embedding_backend: str = "hashing",
    reranker: str = "fusion",
    collection_name: str = "contextflow_eval",
) -> tuple[dict, list[dict]]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8-sig"))
    knowledge = create_knowledge_service(
        Settings(
            backend=backend,
            embedding_backend=embedding_backend,
            reranker_backend=reranker,
            qdrant_collection=collection_name,
        )
    )
    try:
        tenant_id = dataset["tenant_id"]
        for document in dataset["documents"]:
            knowledge.ingest_text(tenant_id=tenant_id, **document)

        rows = []
        reciprocal_ranks = []
        for case in dataset["cases"]:
            hits, _, _ = knowledge.retrieve(query=case["query"], tenant_id=tenant_id, limit=5)
            ranked_docs = []
            for hit in hits:
                if hit.chunk.document_id not in ranked_docs:
                    ranked_docs.append(hit.chunk.document_id)
            expected = case["expected_document"]
            rank = ranked_docs.index(expected) + 1 if expected in ranked_docs else None
            reciprocal_ranks.append(1 / rank if rank else 0.0)
            rows.append({"id": case["id"], "query": case["query"], "expected": expected, "rank": rank})

        count = len(rows)
        summary = {
            "backend": backend,
            "embedding_backend": embedding_backend,
            "reranker": reranker,
            "cases": count,
            "recall_at_1": sum(row["rank"] == 1 for row in rows) / count,
            "recall_at_3": sum(row["rank"] is not None and row["rank"] <= 3 for row in rows) / count,
            "mrr": mean(reciprocal_ranks),
        }
        return summary, rows
    finally:
        client = getattr(knowledge.vector_index, "client", None)
        if client is not None and hasattr(client, "close"):
            client.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ContextFlow's retrieval regression set")
    parser.add_argument("--backend", choices=("memory", "qdrant"), default="memory")
    parser.add_argument("--embedding-backend", choices=("hashing", "sentence-transformer"), default="hashing")
    parser.add_argument("--reranker", choices=("fusion", "cross-encoder"), default="fusion")
    parser.add_argument("--dataset", type=Path, default=_DEFAULT_DATA)
    parser.add_argument("--collection", default="contextflow_eval")
    args = parser.parse_args()
    summary, rows = evaluate(
        args.dataset, args.backend, args.embedding_backend, args.reranker, args.collection
    )
    print(
        f"backend={summary['backend']} embedding={summary['embedding_backend']} "
        f"reranker={summary['reranker']} cases={summary['cases']}"
    )
    print(
        f"recall@1={summary['recall_at_1']:.3f} "
        f"recall@3={summary['recall_at_3']:.3f} MRR={summary['mrr']:.3f}"
    )
    print()
    print("case  rank  expected document  query")
    for row in rows:
        rank = str(row["rank"]) if row["rank"] else "MISS"
        print(f"{row['id']:<5} {rank:<5} {row['expected']:<18} {row['query']}")


if __name__ == "__main__":
    main()

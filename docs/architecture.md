# Architecture and decisions

## Start as a modular monolith

One FastAPI process with explicit ingestion, retrieval, generation, and storage modules keeps local iteration and failure diagnosis simple. Separate services are deferred until measured load or team boundaries justify their operational cost.

## Keep source provenance in the retrieval contract

Each chunk carries a stable document ID, content-derived document version, ordinal, section, and exact character offsets. The answer layer can only cite retrieved chunk IDs. This makes citations auditable and lets us detect stale citations after a source changes.

## Establish a baseline before adding sophistication

The first retriever will be simple and measurable. Dense search, BM25 fusion, reranking, and context compression will be introduced as distinct steps and compared on the same evaluation cases. A small, versioned retrieval benchmark with per-query regressions is a project differentiator; headline numbers will only be reported from actual runs.

## Storage boundaries

PostgreSQL is the source of truth for documents and ingestion status. Qdrant stores vector points and the metadata needed for tenant filtering and citation resolution. During local Phase 1, an in-memory adapter may be used for unit tests; production-style integration uses Qdrant.

## Security boundaries

Tenant ID is part of document and chunk identity and must be applied as a retrieval filter. Retrieved text is untrusted data, never instructions. Raw prompts and document bodies should not be emitted to logs by default.

## Deferred decisions

LangGraph, Redis, provider routing, frontend, and full tracing are intentionally postponed until the retrieval path has a working baseline. This limits coupled moving parts while learning each layer.

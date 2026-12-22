# Architecture and decisions

## Start as a modular monolith

One FastAPI process with explicit ingestion, retrieval, generation, and storage modules keeps local iteration and failure diagnosis simple. Separate services are deferred until measured load or team boundaries justify their operational cost.

## Keep source provenance in the retrieval contract

Each chunk carries a stable document ID, content-derived document version, ordinal, section, and exact character offsets. The answer layer can only cite retrieved chunk IDs. This makes citations auditable and lets us detect stale citations after a source changes.

## Establish a baseline before adding sophistication

The first retriever is simple and measurable. Dense search, BM25 fusion, reranking, and context compression are distinct steps and can be compared on the same versioned cases. A small retrieval benchmark with per-query regressions is a project differentiator; headline numbers come from actual runs only.

## Storage boundaries

PostgreSQL is planned as the source of truth for documents and ingestion status. Qdrant stores chunk vectors and payloads needed for tenant filtering, citations, and rebuilding the in-memory BM25 snapshot after restart. Embedded Qdrant is convenient for a single local process; the same adapter can connect to a Qdrant server. The current API accepts document text directly; file upload and durable document cataloging are later ingestion work.

## Security boundaries

Tenant ID is part of document and chunk identity and is applied in vector retrieval. BM25 statistics are computed for the requested tenant. Retrieved text is untrusted data, never instructions. Raw prompts and document bodies are not emitted to logs by default.

Agent conversation state and audit events are checkpointed by thread. A thread is bound to its first team, and every operation checks that owner before changing state. Audit events record the selected route, tool outcome, and human approval decision with a timestamp; event metadata excludes the raw request. The SQLite checkpoint database is a local development store, not a tamper-proof compliance ledger. Sensitive actions remain unexecuted because no action adapter is configured.

## Gateway control plane

The standalone gateway exposes an OpenAI-compatible completion endpoint and accepts a team ID header from callers. Provider adapters implement one completion contract; the first adapter supports OpenAI-compatible endpoints such as OpenAI and Ollama. The orchestrator applies team request buckets, reported-cost budget checks, bounded retries, ordered fallback, and per-provider circuit breakers. Metrics include provider failures, fallback count, token totals, spend, and latency percentiles. The current state is process-local and resets on restart. Shared Redis limits, durable spend accounting, provider-native Anthropic support, and model routing remain subsequent Phase 3 work.

## Deferred decisions

The system remains a modular monolith for now. The `/ask` API sends prompts through the gateway client interface, and only returns citations that resolve to selected context chunks. A deterministic extractive gateway is available for local demos; production calls target the standalone OpenAI-compatible gateway service. Redis, frontend, and full tracing are deferred until the local control plane has been exercised with real providers.

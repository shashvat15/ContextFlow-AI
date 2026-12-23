# Architecture and decisions

## Start as a modular monolith

One FastAPI process with explicit ingestion, retrieval, generation, and storage modules keeps local iteration and failure diagnosis simple. Separate services are deferred until measured load or team boundaries justify their operational cost.

## Keep source provenance in the retrieval contract

Each chunk carries a stable document ID, content-derived document version, ordinal, section, and exact character offsets. The answer layer can only cite retrieved chunk IDs. This makes citations auditable and lets us detect stale citations after a source changes.

## Establish a baseline before adding sophistication

The first retriever is simple and measurable. Dense search, BM25 fusion, reranking, and context compression are distinct steps and can be compared on the same versioned cases. A small retrieval benchmark with per-query regressions is a project differentiator; headline numbers come from actual runs only.

## Storage boundaries

PostgreSQL is planned as the source of truth for documents and ingestion status. Qdrant stores chunk vectors and payloads needed for tenant filtering, citations, and rebuilding the in-memory BM25 snapshot after restart. Embedded Qdrant is convenient for a single local process; the same adapter can connect to a Qdrant server. The React console uploads local Markdown/text files by reading them in the browser and sending their text through the document API. A durable document catalog remains later ingestion work.

## Security boundaries

Tenant ID is part of document and chunk identity and is applied in vector retrieval. BM25 statistics are computed for the requested tenant. Retrieved text is untrusted data, never instructions. Raw prompts and document bodies are not emitted to logs by default.

The answer service blocks a narrow set of explicit direct prompt-injection patterns before retrieval/generation. Retrieved passages are not rejected by keyword because they are source material; they are labeled as untrusted in the context and system message, and tool routing never runs instructions found in passages. This rule-based input guard is defense in depth, not a complete injection classifier. The 20-case security golden set is a regression fixture, not evidence of general detection accuracy.

Agent conversation state and audit events are checkpointed by thread. A thread is bound to its first team, and every operation checks that owner before changing state. Audit events record the selected route, tool outcome, and human approval decision with a timestamp; event metadata excludes the raw request. The SQLite checkpoint database is a local development store, not a tamper-proof compliance ledger. Sensitive actions remain unexecuted because no action adapter is configured.

## Gateway control plane

The standalone gateway exposes an OpenAI-compatible completion endpoint and accepts team and user IDs from the trusted application boundary. Provider adapters implement one completion contract for OpenAI-compatible APIs (including Ollama) and Anthropic's native Messages API. An explainable router selects a configured simple or complex model from an explicit request hint or prompt length, output budget, and task markers. The orchestrator applies team and user token buckets, preflights projected spend, records actual usage cost in SQLite, retries transient provider failures, falls back in order, and maintains per-provider circuit breakers. Redis Lua updates both token buckets atomically across workers. Provider failures, fallback count, tokens, spend, and latency percentiles are exposed as gateway metrics. Token prices and model IDs are deployment configuration because model rates and availability differ by provider.

The SQLite ledger is a durable single-host development option. A multi-host deployment should move spend accounting to PostgreSQL. Circuit state and in-process metrics are not shared between workers; distributed circuit state and Prometheus export are later observability/deployment work. Local token buckets are available when Redis is not configured, but do not coordinate across workers.

## Deferred decisions

The system remains a modular monolith for now. The `/ask` API sends prompts through the gateway client interface, and only returns citations that resolve to selected context chunks. A deterministic extractive gateway is available for local demos; configured model-backed calls target the standalone gateway service. SQLite and in-process metrics remain single-host development choices.

## Local deployment shape

```mermaid
flowchart LR
    Browser --> Web[React console]
    Web --> API[FastAPI application]
    API --> Qdrant[(Qdrant)]
    API --> Gateway[LLM gateway]
    API --> AgentDB[(Agent SQLite checkpoints)]
    Gateway --> Redis[(Redis rate limits)]
    Gateway --> SpendDB[(Spend SQLite ledger)]
    Gateway --> Provider[Configured LLM provider]
    API -. OTLP traces .-> Jaeger
    Gateway -. OTLP traces .-> Jaeger
    Prometheus --> API
    Prometheus --> Gateway
    Grafana --> Prometheus
```

Docker Compose publishes local development ports on loopback. Qdrant, Redis, gateway spend state, and agent checkpoints use named volumes. A model provider is optional for booting the stack but required for model-backed `/ask` responses. Provider credentials and token prices are supplied through `.env` and are not copied into the image.

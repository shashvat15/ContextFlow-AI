# ContextFlow AI

ContextFlow is a learning-oriented knowledge assistant built around traceable retrieval. Its central design goal is that every answer citation can be followed back to a specific source document version and character range. Retrieval changes are compared with a versioned golden set so quality claims come from reproducible runs.

## Current progress

Phase 1 includes deterministic Markdown/text ingestion, provenance-preserving chunks, embedding interfaces, tenant-filtered Qdrant and in-memory vector indexes, tenant-aware BM25, reciprocal-rank fusion, optional cross-encoder reranking, budgeted context assembly, citation ID validation, and ingestion, retrieval, and grounded answer APIs. Phase 2 adds a deterministic LangGraph supervisor, grounded retrieval route, bounded arithmetic tool, SQLite-backed thread checkpoints, and interrupt/resume human approval for sensitive action requests. Approved requests are recorded, but no sensitive action executor is configured. Phase 3 includes OpenAI-compatible providers (including Ollama), Anthropic's native Messages API, simple/complex model routing, team and user token buckets, durable SQLite spend ledgers, per-provider retries and circuit breakers, ordered fallback, and provider/accounting metrics. Redis provides shared rate limits across gateway workers.

## Run with persistent local Qdrant

Requires Python 3.11+.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[qdrant,agents,gateway,dev]"
Copy-Item .env.qdrant.example .env
python -m uvicorn app.main:app --reload --env-file .env
```

This uses Qdrant's embedded local storage under `.data/qdrant`; it needs no Docker service and persists across restarts. The sample uses deterministic hashing vectors for quick setup. To use semantic local embeddings, install `pip install -e ".[qdrant,embeddings,agents,gateway,dev]"` and change `EMBEDDING_BACKEND=sentence-transformer`; the first model use downloads model weights. For a Qdrant server instead, set `QDRANT_URL=http://127.0.0.1:6333` and start `docker compose up -d qdrant`. The compose image is pinned to Qdrant v1.21.0.

Open `http://127.0.0.1:8000/docs`. `POST /documents` accepts document ID, tenant ID, source name, and content. `POST /retrieve` returns ranked chunks and provenance. `POST /ask` sends retrieved context through the configured gateway and returns only citations verified against that context. `POST /agent/chat` routes a team thread to grounded retrieval, the safe calculator, or a human approval pause for sensitive requests. It returns `pending_approval`; continue the thread via `POST /agent/approval` with `tenant_id`, `thread_id`, and `approved`. Both agent routes return `audit_events` from the persisted thread, including route selection, tool completion, and approval requests and decisions. Events contain outcome metadata and timestamps, not raw user prompts. Checkpoints live at `.data/agent_checkpoints.sqlite3` by default, configurable through `AGENT_CHECKPOINT_DB`. Threads are owned by the first team to use them. Approval records the decision; no sensitive side effect runs. With `GATEWAY_URL` unset, grounded answers use a deterministic extractive demo adapter and report `demo-extractive`; this is not an LLM. Set `GATEWAY_URL` and `GATEWAY_MODEL` to point at an OpenAI-compatible gateway for model-backed responses. Reingesting writes the new version before removing older vectors. On startup, BM25 rebuilds its lexical snapshot from Qdrant payloads. That full scan is suitable for this small project corpus; a large deployment should persist the lexical index or use a sparse retrieval service. Embedded Qdrant is for a single local process; use the Qdrant server for multiple API workers.

## Retrieval evaluation

The versioned golden set has 50 questions across six short documents. Run the in-memory wiring baseline with:

```powershell
python -m evals.run_retrieval --backend memory
```

The in-memory hashing configuration is guarded by a minimum-metric regression baseline:

```powershell
python -m evals.run_retrieval --backend memory --baseline data/evals/baselines/retrieval_memory_hashing_fusion.json
```

Run the same set through embedded Qdrant:

```powershell
python -m evals.run_retrieval --backend qdrant --embedding-backend hashing
```

A measured local run on the 50-case set returned:

| Backend | Embedder | Reranker | Cases | Recall@1 | Recall@3 | MRR |
|---|---|---|---:|---:|---:|---:|
| Qdrant embedded | Hashing (wiring baseline) | Fusion | 50 | 0.840 | 1.000 | 0.920 |
| Qdrant embedded | all-MiniLM-L6-v2 | Fusion | 50 | 1.000 | 1.000 | 1.000 |
| Qdrant embedded | all-MiniLM-L6-v2 | ms-marco-MiniLM-L6-v2 | 50 | 0.980 | 0.980 | 0.980 |

For the in-memory hashing baseline, document-level context precision@3 is `0.333` and context recall@3 is `1.000`. Each query has one labeled relevant document; precision is the fraction of unique top-three documents matching that label, and recall is whether that labeled document appears in the top three. These results describe only this small, straightforward dataset. They are not a general quality claim. On this set, the cross-encoder dropped case `k04` (secure key storage) from top 1 to outside top 5, so fusion remains the default. This is why the reranker stays configurable and is measured before adoption. The model weights were already cached for these runs; a first semantic embedding or cross-encoder run downloads them.

## Tests

```powershell
python -m pytest -q
```

The suite includes embedded Qdrant restart coverage, tenant-safe replacement, 50-case retrieval regression, 30-case agent routing evaluation, 20-case direct-injection checks, persistent agent thread tests, and injected-document prompt-boundary checks.

See [architecture decisions](docs/architecture.md) for design trade-offs.

## Run the LLM gateway

The gateway is a separate FastAPI process. Configure each provider slot with `GATEWAY_PRIMARY_PROVIDER` (or secondary) as `openai_compatible` or `anthropic`. OpenAI-compatible slots use a base URL, such as OpenAI or Ollama. Anthropic uses its native Messages API and an API key. Configure simple and complex model IDs and their input/output prices in USD per million tokens. For local models, set all four tier prices to `0`. The gateway reserves a conservative maximum cost before calling a provider, then records actual usage cost in SQLite. A request is rejected if pricing is missing or projected spend exceeds either limit. Set `GATEWAY_SERVER_API_KEY` and the matching app-side `GATEWAY_API_KEY` when the gateway is reachable outside a trusted local process. Pass `x-contextflow-user-id` from the authenticated application identity to enforce the user limit; without it, calls share the `team-shared` budget.

Start Redis and Qdrant with:

```powershell
docker compose up -d redis qdrant
```

Then start the gateway:

```powershell
python -m uvicorn app.gateway.server:app --port 8001 --env-file .env
```

Point ContextFlow at it with `GATEWAY_URL=http://127.0.0.1:8001`. The gateway exposes `/v1/chat/completions`, `/routing`, and `/metrics`. Redis enforces atomic token buckets for both team and user across gateway processes. SQLite persists individual spend records and atomically checks team and user caps. Circuit state and in-memory latency/provider metrics are process-local, so each worker reports its own circuit and metrics snapshot. The included local Redis service has persistent storage enabled.

## Observability

The API exports bounded-cardinality HTTP request counts and latency histograms at `http://127.0.0.1:8000/metrics`. The gateway keeps its JSON diagnostics at `/metrics` and exports Prometheus text metrics at `/metrics/prometheus`, including token totals, provider outcomes, estimated cost, fallbacks, and latency summary values. Start Prometheus and Grafana after starting the API and gateway:

```powershell
docker compose up -d prometheus grafana
```

Prometheus scrapes both local services every 15 seconds. Open Grafana at `http://127.0.0.1:3000` (local admin credentials are `admin` / `contextflow-local`) and select the provisioned **ContextFlow Overview** dashboard. The dashboard shows API request rates and p95 latency, agent route selections, gateway request/error rates, token rates, estimated cost, and provider outcomes. Metrics are in-process snapshots and reset when a service restarts; run one process per service for this local setup.

Optional distributed traces use OpenTelemetry OTLP over HTTP. Install the SDK and exporter, then start Jaeger with the dashboards:

```powershell
pip install -e ".[observability]"
docker compose up -d prometheus grafana jaeger
```

Set `OTEL_EXPORTER_OTLP_ENDPOINT=http://127.0.0.1:4318` in `.env` before starting the API and gateway. Jaeger is available at `http://127.0.0.1:16686`. Traces cover API requests, retrieval, answer generation, agent invocation, and gateway requests; trace attributes omit prompts and tenant/user IDs. Jaeger’s local all-in-one storage is in memory, so traces clear on restart. The tracing SDK is optional and the application remains usable when it is not installed or configured.

## Web console

Install and run the React console after the API is running:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://127.0.0.1:5173`. The console includes grounded and agent chat, locally saved conversation history, source and character-range inspection, document uploads, approval decisions, evaluation summaries, and links to Grafana and Jaeger. Set `VITE_API_BASE_URL` to point it at an API on a different host. The API allows the local Vite origins by default; configure `FRONTEND_ORIGINS` as a comma-separated allowlist for other origins.

## Docker Compose deployment

The compose stack builds the API, gateway, and web console and starts Qdrant, Redis, Prometheus, Grafana, and Jaeger. Copy the environment template and configure at least one gateway provider slot with its URL, simple/complex model IDs, and token prices before making model-backed requests:

```powershell
Copy-Item .env.example .env
# Edit .env and fill GATEWAY_PRIMARY_* provider settings.
docker compose up --build -d
docker compose ps
```

Open the web console at `http://127.0.0.1:8080`, API docs at `http://127.0.0.1:8000/docs`, Grafana at `http://127.0.0.1:3000`, and Jaeger at `http://127.0.0.1:16686`. Container health checks cover the web, API, gateway, Qdrant, and Redis. The app and gateway persist SQLite state in named volumes; Qdrant and Redis also persist their data. `docker compose down` stops containers and preserves those volumes. For Ollama running on the host, set its provider URL to `http://host.docker.internal:11434/v1`. Set `VITE_API_BASE_URL` before building if the browser must reach the API at a different host or port. Local admin credentials for Grafana are documented above.

The compose build was added after the local Python and frontend suites. This workspace has no Docker executable, so image builds and the end-to-end stack startup still need to be checked on a Docker-enabled machine.

See the [five-minute demo walkthrough](docs/demo-script.md) for a local run and an interview-oriented explanation of the main system boundaries.

## Continuous integration

GitHub Actions runs Ruff and the Python integration/unit suite on Python 3.11 and 3.12, then installs the locked frontend dependencies and runs the TypeScript production build on Node 22 for pushes and pull requests.

Dependabot checks Python packages, the frontend lockfile, and GitHub Actions weekly and opens bounded update pull requests.

## Agent routing and security evaluation

The 30-case routing set measures retrieval/tool/escalation selection. A separate 20-case direct-injection set measures the narrow rule-based detector. Run both with:

```powershell
python -m evals.run_agent_routing
python -m evals.run_security
```

The current curated run measured routing accuracy `1.000` and direct-injection precision/recall/F1 `1.000`. These are results for these small, authored cases only. The direct detector catches explicit override and prompt-exfiltration phrases; it is not a general prompt-injection classifier. Retrieved documents remain untrusted evidence: the context and system messages state that explicitly, and tests confirm injected document text is not treated as a tool request.

For answer quality, `evals.run_answer_quality` evaluates faithfulness and answer relevance with an LLM judge routed through the configured gateway. It runs each golden question through the answer path, then makes a separate judge call. Run a small smoke check before the full 50-case set:

```powershell
python -m evals.run_answer_quality --limit 3
python -m evals.run_answer_quality
```

Each case makes two model requests, so the full evaluation makes 100 requests. The judge returns 0–1 scores and short rationales; hallucination rate is the fraction of answers with faithfulness below 0.5. Judge scores depend on the selected model and are diagnostic until repeated against a fixed model and reviewed by humans. Demo extractive mode cannot serve as an LLM judge. The evaluator’s parsing and aggregation are covered by deterministic tests; run the model-backed evaluation with the gateway/model configuration used for deployment.

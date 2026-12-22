# ContextFlow AI

ContextFlow is a learning-oriented knowledge assistant built around traceable retrieval. Its central design goal is that every answer citation can be followed back to a specific source document version and character range. Retrieval changes are compared with a versioned golden set so quality claims come from reproducible runs.

## Current progress

Phase 1 includes deterministic Markdown/text ingestion, provenance-preserving chunks, embedding interfaces, tenant-filtered Qdrant and in-memory vector indexes, tenant-aware BM25, reciprocal-rank fusion, optional cross-encoder reranking, budgeted context assembly, citation ID validation, and ingestion, retrieval, and grounded answer APIs. Phase 2 adds a deterministic LangGraph supervisor, grounded retrieval route, bounded arithmetic tool, SQLite-backed thread checkpoints, and interrupt/resume human approval for sensitive action requests. Approved requests are recorded, but no sensitive action executor is configured. Qdrant embedded storage is verified across client restarts. Hashing vectors are included for deterministic wiring checks; they are not semantic embeddings. The gateway starter remains in `prototypes/phase3_gateway/` for Phase 3.

## Run with persistent local Qdrant

Requires Python 3.11+.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[qdrant,agents,dev]"
Copy-Item .env.qdrant.example .env
python -m uvicorn app.main:app --reload
```

This uses Qdrant's embedded local storage under `.data/qdrant`; it needs no Docker service and persists across restarts. The sample uses deterministic hashing vectors for quick setup. To use semantic local embeddings, install `pip install -e ".[qdrant,embeddings,dev]"` and change `EMBEDDING_BACKEND=sentence-transformer`; the first model use downloads model weights. For a Qdrant server instead, set `QDRANT_URL=http://127.0.0.1:6333` and start `docker compose up -d qdrant`. The compose image is pinned to Qdrant v1.21.0.

Open `http://127.0.0.1:8000/docs`. `POST /documents` accepts document ID, tenant ID, source name, and content. `POST /retrieve` returns ranked chunks and provenance. `POST /ask` sends retrieved context through the configured gateway and returns only citations verified against that context. `POST /agent/chat` routes a team thread to grounded retrieval, the safe calculator, or a human approval pause for sensitive requests. It returns `pending_approval`; continue the thread via `POST /agent/approval` with `tenant_id`, `thread_id`, and `approved`. Both agent routes return `audit_events` from the persisted thread, including route selection, tool completion, and approval requests and decisions. Events contain outcome metadata and timestamps, not raw user prompts. Checkpoints live at `.data/agent_checkpoints.sqlite3` by default, configurable through `AGENT_CHECKPOINT_DB`. Threads are owned by the first team to use them. Approval records the decision; no sensitive side effect runs. With `GATEWAY_URL` unset, grounded answers use a deterministic extractive demo adapter and report `demo-extractive`; this is not an LLM. Set `GATEWAY_URL` and `GATEWAY_MODEL` to point at an OpenAI-compatible gateway for model-backed responses. Reingesting writes the new version before removing older vectors. On startup, BM25 rebuilds its lexical snapshot from Qdrant payloads. That full scan is suitable for this small project corpus; a large deployment should persist the lexical index or use a sparse retrieval service. Embedded Qdrant is for a single local process; use the Qdrant server for multiple API workers.

## Retrieval evaluation

The versioned golden set has 30 questions across six short documents. Run the in-memory wiring baseline with:

```powershell
python -m evals.run_retrieval --backend memory
```

Run the same set through embedded Qdrant:

```powershell
python -m evals.run_retrieval --backend qdrant --embedding-backend hashing
```

A measured local run returned:

| Backend | Embedder | Reranker | Cases | Recall@1 | Recall@3 | MRR |
|---|---|---|---:|---:|---:|---:|
| Qdrant embedded | Hashing (wiring baseline) | Fusion | 30 | 0.833 | 1.000 | 0.917 |
| Qdrant embedded | all-MiniLM-L6-v2 | Fusion | 30 | 1.000 | 1.000 | 1.000 |
| Qdrant embedded | all-MiniLM-L6-v2 | ms-marco-MiniLM-L6-v2 | 30 | 0.967 | 0.967 | 0.967 |

These results describe only this small, straightforward dataset. They are not a general quality claim. On this set, the cross-encoder dropped case `k04` (secure key storage) from top 1 to outside top 5, so fusion remains the default. This is why the reranker stays configurable and is measured before adoption. For a semantic embedding plus cross-encoder run, install `pip install -e ".[qdrant,embeddings,dev]"`, then run `python -m evals.run_retrieval --backend qdrant --embedding-backend sentence-transformer --reranker cross-encoder`. This downloads both model weights.

## Tests

```powershell
python -m pytest -q
```

The suite includes embedded Qdrant restart coverage, tenant-safe replacement, retrieval evaluation, and persistent agent thread tests for ownership, calculator safety, approval interrupts, and resume.

See [architecture decisions](docs/architecture.md) for design trade-offs.

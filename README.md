# ContextFlow AI

ContextFlow is a learning-oriented knowledge assistant built around traceable retrieval. Its central design goal is that every answer citation can be followed back to a specific source document version and character range. Retrieval changes will be compared with a versioned golden set so quality claims come from reproducible runs.

## Current progress

Phase 1 now has deterministic Markdown/text ingestion, provenance-preserving chunks, embedding interfaces, tenant-filtered Qdrant and in-memory vector indexes, tenant-aware BM25, reciprocal-rank fusion, optional cross-encoder reranking, budgeted context assembly, citation ID validation, and an API for ingestion and retrieval. The default API backend uses an in-memory index and deterministic hashing vectors for wiring checks only; those vectors are not semantic embeddings. The previous standalone gateway starter is preserved in `prototypes/phase3_gateway/` for the later gateway phase.

## Quick start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
python -m uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000/docs`. To use a local Sentence Transformer and Qdrant adapter, install `pip install -e ".[phase1,dev]"`; the first model use downloads model weights. The Qdrant adapter accepts a configured client so local and remote deployments can use the same retrieval contract.

Example API calls:

```powershell
$doc = @{ document_id = 'limits-v1'; tenant_id = 'team-a'; source_name = 'limits.md'; content = '# Limits`n`nA token bucket refills steadily and permits short bursts.' } | ConvertTo-Json
Invoke-RestMethod -Method Post http://127.0.0.1:8000/documents -ContentType 'application/json' -Body $doc
$query = @{ tenant_id = 'team-a'; query = 'How does a token bucket refill?' } | ConvertTo-Json
Invoke-RestMethod -Method Post http://127.0.0.1:8000/retrieve -ContentType 'application/json' -Body $query
```

`POST /documents` replaces the indexed version when the same tenant and document ID are ingested again. `POST /retrieve` returns ranked chunks with source offsets and a context block marked as untrusted reference data. Generation is intentionally waiting for the shared gateway interface so model calls are not wired around the gateway phase.

## Tests

```powershell
python -m pytest -q
```

## Architecture direction

FastAPI exposes ingestion and retrieval. PostgreSQL will track document versions and ingestion runs; Qdrant will index chunk vectors. Dense and BM25 retrieval are fused, then optionally reranked. Source metadata travels with every chunk, and citation IDs are checked against the context actually supplied to generation. Later phases add LangGraph, the shared LLM gateway, evaluations, observability, and the React UI.

See [architecture decisions](docs/architecture.md) for the reasons and trade-offs.


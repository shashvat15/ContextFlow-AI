# ContextFlow AI

ContextFlow is a learning-oriented knowledge assistant built around traceable retrieval. Its central design goal is that every answer citation can be followed back to a specific source document version and character range. Retrieval changes will be compared with a versioned golden set so quality claims come from reproducible runs.

## Current progress

Phase 1 starts with document ingestion and deterministic chunking. The previous standalone gateway starter is preserved in `prototypes/phase3_gateway/` for the later gateway phase; it is not wired into ContextFlow yet.

## Quick start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
pytest
```

## Architecture direction

FastAPI will expose ingestion, retrieval, and answer endpoints. PostgreSQL will track document versions and ingestion runs; Qdrant will index chunk vectors. Dense and BM25 retrieval will be fused, then optionally reranked. Source metadata will travel with every chunk, and citation IDs will be checked against the context actually supplied to generation. Later phases add LangGraph, the shared LLM gateway, evaluations, observability, and the React UI.

See [architecture decisions](docs/architecture.md) for the reasons and trade-offs.

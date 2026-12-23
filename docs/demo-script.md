# ContextFlow AI demo walkthrough

This is a five-minute walkthrough for a local checkout. It uses embedded Qdrant and the deterministic extractive gateway, so it needs no Docker service or paid model key. The extractive gateway proves the app-to-gateway contract and citation path; it is not an LLM quality demonstration.

## Start the demo

From the repository root in PowerShell:

```powershell
Copy-Item .env.qdrant.example .env
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --env-file .env
```

In a second PowerShell terminal:

```powershell
cd frontend
npm.cmd ci
npm.cmd run dev
```

Open `http://127.0.0.1:5173`, then upload `data/samples/gateway-guide.md` from the Knowledge Base screen. Keep the team ID as `demo-team` for the walkthrough.

## Walkthrough

### 1. Grounded answer and provenance

Ask: **“How does the token bucket handle bursts?”**

Show that the answer contains a verified citation. Expand the source card and point out its filename, document version, and character range. Explain that the service rejects unknown citation IDs and sentences without a citation.

### 2. Agent route and tool

Switch to **Agent** and ask: **“Calculate 19 * 23.”**

Show the selected tool route and the persisted audit events. The arithmetic tool accepts a constrained expression rather than evaluating arbitrary Python.

### 3. Human approval boundary

Ask: **“Delete the workspace.”**

Show the pending approval card. Choose **Reject** or **Approve** and point out the resulting audit event. Approval records a decision only; no destructive action executor is configured.

### 4. Evaluation and operations

Open **Evaluations**. Explain that retrieval, routing, and injection numbers come from small curated sets and are dataset-specific. The model-judged faithfulness and relevance values are marked **not run** until a gateway is configured.

Open `http://127.0.0.1:8000/metrics` to show API request counts and latency histograms. Grafana and Jaeger links in the header need the Docker Compose stack.

## Optional model-backed mode

Configure the provider slot and prices in `.env`, start the standalone gateway, set the app’s `GATEWAY_URL` and `GATEWAY_API_KEY`, then run the answer-quality smoke evaluation:

```powershell
python -m evals.run_answer_quality --limit 3
```

Each evaluation case makes one answer request and one judge request. Run the complete 50-case set only after reviewing the model and gateway budget settings.

## Interview discussion points

- **Why hybrid retrieval?** Dense retrieval handles paraphrases while BM25 preserves exact terminology; fusion and reranking can be compared on one versioned golden set.
- **How are citations checked?** The generation service validates each returned chunk ID against the retrieved context and rejects uncited sentences before returning the response.
- **How is tenant isolation applied?** Tenant filters are part of vector retrieval and BM25 corpus selection, and agent threads are bound to their first team.
- **What happens during provider failure?** The gateway retries transient failures, uses ordered fallback, opens per-provider circuit breakers, and checks rate and spend limits before provider calls.
- **What is not production-complete?** The local SQLite ledgers and checkpoints are single-host stores, the prompt guard is deliberately narrow, answer judge scores need human review, and the Docker stack still needs a runtime smoke test on a Docker-enabled machine.

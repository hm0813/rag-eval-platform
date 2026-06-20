# RagGauge — a RAG Evaluation Platform

**Most teams ship a RAG system without ever measuring whether it's *lying*.** RagGauge
is a self-hostable platform that ingests a knowledge base, runs a retrieval-augmented
generation pipeline, and **grades every answer** on faithfulness, hallucination,
answer-relevance, and retrieval quality — using an **LLM-as-judge**, executed through an
**asynchronous worker pipeline** with **live progress streamed over WebSockets**.

It's two hard things in one system: the **AI evaluation logic** (how do you score whether
an answer is grounded in its sources?) and the **production infrastructure** to run those
evaluations at scale (queue, workers, job tracking, real-time updates).

```
┌──────────┐   POST /eval/runs     ┌──────────────┐   enqueue    ┌─────────────┐
│ Dashboard │ ───────────────────▶ │   FastAPI    │ ───────────▶ │   Redis      │
│ (browser) │ ◀─── WebSocket ───── │   API        │              │  (job queue) │
└──────────┘   live progress       └──────┬───────┘              └──────┬──────┘
                                           │                            │ job
                          read/write       │                            ▼
                                           │                     ┌─────────────┐
                            ┌──────────────▼─────────┐  publish   │ Arq Worker  │
                            │  Postgres + pgvector    │ ◀───────── │  pipeline   │
                            │  docs · chunks · vectors│  progress  │             │
                            │  eval runs · job state  │ ─────────▶ │ retrieve →  │
                            └─────────────────────────┘  (pub/sub) │ generate →  │
                                                                    │ judge (LLM) │
                                                                    └─────────────┘
```

## How the pipeline works

1. **Ingest** — documents are chunked, embedded (`sentence-transformers`), and stored as
   vectors in **Postgres + pgvector**.
2. **Submit an eval run** — a dataset of questions (optionally with reference answers) plus
   the metrics to compute. The API persists a job and enqueues it on **Redis**.
3. **Async worker** ([Arq](https://arq-docs.helpmanual.io/)) processes each item:
   **retrieve** top-k chunks by cosine similarity → **generate** a grounded answer with
   an **LLM (Anthropic API)** → **judge** the answer across the selected metrics (each
   judge is its own structured LLM call, run concurrently).
4. **Live progress** — the worker writes job state to Postgres and publishes per-item
   events to a Redis pub/sub channel; the API relays them to the browser over a
   **WebSocket**, so the dashboard fills in scores as each item finishes.

This mirrors a real production reporting pipeline (background workers + job tracking +
WebSocket progress) rather than a synchronous toy.

## Metrics (LLM-as-judge)

| Metric | What it measures | Needs reference? |
|---|---|---|
| **Faithfulness** | Fraction of the answer's claims actually supported by the retrieved context | No |
| **Answer relevance** | Whether the answer addresses the question | No |
| **Context precision** | Fraction of retrieved passages that were relevant | No |
| **Hallucination** | Statements unsupported by / contradicting the context (lower is better) | No |
| **Context recall** | Whether retrieval surfaced enough to cover the reference answer | Yes |
| **Answer correctness** | Generated answer vs. the reference answer | Yes |

Each judge returns a normalized score **and its reasoning**, so the dashboard shows *why* a
score was given — not just a number.

## Quickstart

```bash
cp .env.example .env
# add your ANTHROPIC_API_KEY to .env
docker compose up --build
```

Then open **http://localhost:8000** and:
1. Paste a document and **Ingest** it.
2. Add a few questions (one per line; `question :: reference answer` to enable
   ground-truth metrics).
3. **Run evaluation** and watch the scores stream in live.

Or seed a sample run from the CLI:

```bash
python scripts/seed.py
```

### Run fully offline

No API key handy? Set `EMBEDDING_PROVIDER=hash` in `.env` to use the dependency-free
embedder (the LLM judges still need `ANTHROPIC_API_KEY`). The embedding provider is a
swappable interface — `local` (sentence-transformers) vs `hash` — selected by env var.

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/documents` | Ingest `{filename, content}` (chunk + embed + index) |
| `POST` | `/api/documents/upload` | Ingest an uploaded file |
| `GET`  | `/api/documents` | List indexed documents |
| `POST` | `/api/eval/runs` | Create an eval run (enqueues a worker job) |
| `GET`  | `/api/eval/runs` | List runs |
| `GET`  | `/api/eval/runs/{id}` | Run detail with per-item scores |
| `WS`   | `/ws/eval/{id}` | Live progress stream for a run |

## Tech stack

**Python · FastAPI · Postgres + pgvector · Redis · Arq · WebSockets · Anthropic API ·
sentence-transformers · Docker Compose**

## Design decisions worth discussing

- **Why an async worker instead of evaluating inline?** Eval runs are long (N items ×
  several LLM judge calls). A queue + workers keeps the API responsive, makes runs
  horizontally scalable, and survives restarts because job state lives in Postgres.
- **Why pub/sub for progress?** It decouples the worker process from the API process —
  the worker doesn't hold any client connection; any API replica can relay a run's events.
- **Why LLM-as-judge?** Grounding/faithfulness has no cheap automatic metric; a structured
  judge call with forced JSON output is the current best practice, and returning the
  judge's reasoning makes scores auditable.
- **Pluggable embeddings** behind one interface so the platform runs offline in CI/demo
  (`hash`) or with real semantic search (`local`) without code changes.

## Project layout

```
backend/app/
  rag/        chunking · embeddings (pluggable) · pgvector store · pipeline
  eval/       metrics (LLM-as-judge) · concurrent per-item runner
  workers/    Arq worker: retrieve → generate → judge, with job tracking
  api/        document + eval REST routes, WebSocket progress endpoint
  llm/        single Anthropic client wrapper (generation + structured judging)
backend/static/index.html   single-page dashboard
docker-compose.yml          postgres+pgvector, redis, api, worker
```

---

<sub>Résumé bullet — *Built RagGauge, a self-hostable RAG evaluation platform (FastAPI,
Postgres/pgvector, Redis, Anthropic API): an async worker pipeline that retrieves,
generates, and scores answers on faithfulness/hallucination/relevance via LLM-as-judge,
with job tracking and live WebSocket progress.*</sub>

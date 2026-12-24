# Docs support agent

A support agent that answers developer questions from a product's documentation, shows the source of every statement, and reports on its own usage.

The corpus in this repository is the public [Pipecat documentation](https://github.com/pipecat-ai/docs) (637 pages). The docs are fetched at run time and are not stored in this repository.

## What it does

1. **Ingest.** A pipeline clones the docs repository, cleans the MDX, splits each page at its headings, embeds the chunks with a local model and loads them into Postgres (`pgvector`). The run is incremental: unchanged pages are skipped, removed pages are deleted.
2. **Retrieve.** A question is embedded and matched against 8,160 chunks. Three modes exist (vector, keyword, hybrid with Reciprocal Rank Fusion) so they can be compared.
3. **Answer.** A LangGraph agent with two tools answers the question. It must answer only from search results and cite them as `[1]`, `[2]`. When the docs do not cover the question, it says so with a fixed sentence.
4. **Log and report.** Every question, tool call, citation and latency is written to Postgres. A rollup job builds daily metrics. The agent's second tool answers questions about this data with read-only SQL, and a dashboard shows it.

```
docs repo ──> ingest (clean, chunk, embed) ──> Postgres + pgvector
                                                    │
browser ── Next.js UI ── SSE ── FastAPI ── LangGraph agent ──┬─ search_docs      (retrieval)
                                    │                        └─ query_analytics  (validated read-only SQL)
                                    └── usage log ──> daily rollup ──> dashboard
```

## Measured results

Retrieval, on 60 hand-written questions (`backend/evals/retrieval_questions.jsonl`), 2026-12-18, Apple M-series laptop CPU. A question is a hit at k when one of the first k chunks comes from a correct page.

| Mode | hit@1 | hit@3 | hit@5 | MRR@5 | p50 | p95 |
|---|---|---|---|---|---|---|
| vector (default) | 0.583 | 0.800 | 0.833 | 0.692 | 9 ms | 10 ms |
| keyword (Postgres full-text) | 0.183 | 0.417 | 0.500 | 0.298 | 12 ms | 29 ms |
| hybrid (RRF of the two) | 0.483 | 0.650 | 0.700 | 0.570 | 20 ms | 34 ms |

Two things did **not** help, and are therefore not in the default path:

- **Hybrid search.** Adding the keyword list lowered hit@5 from 0.833 to 0.700. The questions are written the way a user talks ("my bot keeps talking when the caller starts speaking"), so they share few exact words with the docs, and the keyword list adds wrong candidates. A sweep of the fusion weight from 0 to 1 never beat vector-only.
- **A cross-encoder reranker** (`ms-marco-MiniLM-L-6-v2` on the top 15): hit@1 0.550 against 0.583 without it, at about 480 ms extra per query.

Limits of these numbers: the questions and the labels were written by one person, the gold labels are page-level, and 60 questions give an error margin of roughly ±0.10 on hit@5. Answer quality (is the generated answer correct and fully cited) is **not measured yet**.

## Status

| Part | State |
|---|---|
| Ingestion, retrieval, evaluation | Run and measured (table above) |
| Agent graph, tools, SQL guard, API | Automated tests pass, with a scripted model in place of the LLM |
| MCP server (stdio and HTTP with API keys) | 12 automated tests; run over HTTP against the real index on 2026-12-24 (search works, a search-only key is refused analytics, no key gets 401) |
| CI (GitHub Actions) | Lint, format, backend tests on Postgres + pgvector, frontend type-check, lint and build, Docker image builds |
| Agent with a real LLM (Groq, `openai/gpt-oss-120b`) | Run by hand on a few questions: answers with citations, the SQL tool works. Answer quality is not measured |
| Web UI | Runs locally; type-checks, lints and builds |
| Docker images and Docker Compose | Built and run on 2026-12-18: three containers, ingest and search work inside them |
| Kubernetes manifests | Applied to a local single-node cluster (OrbStack) on 2026-12-18: all pods ready, ingest job run from the CronJob |

## Run it locally

Needs Python 3.12 with [uv](https://docs.astral.sh/uv/), Node 22, and Postgres with the `pgvector` extension.

```bash
createdb docs_agent
cp .env.example .env                # add GROQ_API_KEY for answers

cd backend
uv sync
uv run python -m app.ingest.run     # clone the docs, chunk, embed, load (about 10 minutes)
uv run python -m evals.run_retrieval
uv run uvicorn app.api:app --reload --port 8000

cd ../frontend
npm install && npm run dev          # http://localhost:3000
```

Tests: `cd backend && createdb docs_agent_test && uv run pytest`. They use a separate database and a fake embedder; no model download, no API key, no network.

## MCP server

The agent's two tools are also served over the [Model Context Protocol](https://modelcontextprotocol.io), so any MCP client (Claude Desktop, an IDE, another agent) can search the docs and read the usage data without this app's UI.

| Tool | Scope | What it does |
|---|---|---|
| `search_docs(query, top_k=5)` | `docs:search` | Best passages with page title, URL, section and score |
| `query_analytics(sql)` | `analytics:read` | One validated read-only `SELECT` on the usage views (same guard as the agent) |

Both tools are marked read-only. Two transports:

```bash
cd backend
uv run python -m app.mcp_server                      # stdio, for a local client
uv run python -m app.mcp_server hash-key "<a long random key>"
MCP_API_KEYS='{"<hash>": ["docs:search"]}' uv run python -m app.mcp_server --http --port 8765   # http://127.0.0.1:8765/mcp
```

Over HTTP every request needs `Authorization: Bearer <key>`. Only SHA-256 hashes of the keys are configured, keys are compared in constant time, and each key carries scopes, so a key can be allowed to search but not to read usage data. The server refuses to start HTTP without keys. Over stdio the client starts the process itself, so it is trusted with both tools.

Claude Desktop (`claude_desktop_config.json`):

```json
{"mcpServers": {"pipecat-docs": {"command": "uv", "args": ["--directory", "/path/to/backend", "run", "python", "-m", "app.mcp_server"]}}}
```

## Design notes

- **Chunk at headings, embed the heading path with the text.** A section body often does not repeat the name of the thing it describes ("Set this to true to enable it"). The heading path "Interruptions > Configuration" carries that context.
- **Local embeddings** (`bge-small-en-v1.5`, 384 dimensions, ONNX Runtime). No per-query API cost and no user text sent to a third party for retrieval. Retrieval takes about 9 ms.
- **Retrieval is a tool, not a fixed step.** The agent can search again with other words, and a question about usage data does not pay for a search.
- **LLM-written SQL is untrusted input.** It must parse as one `SELECT`, may read only an allow-list of one rollup table and three views, gets a `LIMIT`, and runs in a read-only transaction with a statement timeout. The raw tables with question and answer text are not reachable.
- **"Not in the docs" is a logged outcome.** Those questions are listed on the dashboard; they are the backlog for the people who write the docs.

## Not done

- Answer-level evaluation (correctness, citation precision) with a labelled set and a checked LLM judge.
- A larger and independently labelled question set.
- Authentication and rate limiting on the API.
- A larger embedding model or query rewriting, to raise hit@1.

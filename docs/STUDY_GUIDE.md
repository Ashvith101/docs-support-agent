# Study guide

A plain-English guide to every technology in this project. Each section has the same five parts: what it is, why this project needs it, how you use it here, what breaks without it, and a question an interviewer may ask.

Read sections 1 to 8 first. They are the essentials. Sections 9 to 13 are the "production" layer: useful, but the project answers questions without them.

Contents

1. Python and uv
2. Postgres
3. Embeddings (FastEmbed, bge-small)
4. pgvector (the vector database)
5. Chunking
6. RAG and the LLM (Groq)
7. LangGraph (the agent)
8. FastAPI and streaming
9. Next.js, React and TypeScript
10. Evaluation
11. sqlglot and the SQL guard
12. Docker and Docker Compose
13. Kubernetes
14. GitHub Actions (CI/CD)
15. The problems, in detail
16. One question, from start to finish

---

## 1. Python and uv

**What it is.** Python is the language the backend is written in. `uv` is a tool that installs Python packages and keeps them in a folder that belongs only to this project (`backend/.venv`).

**Why this project needs it.** Almost every AI library (LangGraph, FastEmbed, FastAPI) is a Python library. `uv` matters because this project uses about 80 packages. Without an isolated folder, they would mix with the packages of your other projects and break them.

**How you use it here.**

```bash
cd backend
uv sync                      # install everything listed in pyproject.toml
uv run pytest                # run a command inside the project's environment
uv run python -m app.ingest.run
```

Two files matter:

- `pyproject.toml`: the list of packages you asked for ("fastapi", "langgraph", ...).
- `uv.lock`: the exact version of every package that was installed. Another machine that runs `uv sync --frozen` gets the same versions. This is why "it works on my machine" problems go away.

**What breaks without it.** Without Python, nothing runs. Without `uv` you could use `pip` and `venv`, which do the same job more slowly. So `uv` is a convenience; Python is essential.

**Account needed?** No. `uv` was already installed on your Mac.

**Interview question.** "Why do you commit a lock file?" Answer: so that every machine, including CI and the Docker image, installs the same versions. A package update cannot break the build by surprise.

---

## 2. Postgres

**What it is.** A database: a program that stores tables of data and answers questions about them in a language called SQL. It is one of the most used databases in the world.

**Why this project needs it.** The project has two kinds of data, and Postgres holds both:

1. The knowledge: `documents` (637 pages) and `chunks` (8,160 pieces of text).
2. The usage log: `conversations`, `turns` (one row per question), `tool_calls`, `citations`, and `daily_metrics`.

Using one database for both is a deliberate choice. Many tutorials use a separate "vector database" product. One database means one thing to install, one thing to back up, and you can join the two kinds of data in one query. Example: "which doc pages are cited most often" joins `citations` to `chunks` to `documents`.

**How you use it here.**

```bash
psql -d docs_agent                         # open a prompt on the database
\dt                                        # list the tables
SELECT count(*) FROM chunks;               # 8160
SELECT question, answered FROM turns ORDER BY asked_at DESC LIMIT 5;
```

The whole structure is in one file, `backend/app/schema.sql`. Every statement uses `IF NOT EXISTS`, so the file can run on every start without harm. This property is called *idempotent*.

**What breaks without it.** Everything that remembers: no stored docs to search, no usage log, no dashboard.

**Account needed?** No. Postgres 18 was already running on your Mac (installed with Homebrew). I created two databases: `docs_agent` (real data) and `docs_agent_test` (wiped by every test run).

**Interview question.** "Why Postgres and not a dedicated vector database such as Pinecone?" Answer: at 8,000 chunks Postgres with pgvector answers in about 9 ms. A dedicated service adds cost, a network hop and a second system to keep in sync. I would move only if the data grew to tens of millions of vectors.

---

## 3. Embeddings (FastEmbed, bge-small)

**What it is.** An embedding model reads a piece of text and returns a list of numbers. Here the list has 384 numbers. The important property: two texts with similar *meaning* get lists that point in a similar direction, even if they share no words.

"my bot keeps talking when the caller starts speaking" and "Interruptions: let the user cut in" share almost no words. Their embeddings are close. That is the whole trick behind modern search.

**Why this project needs it.** Users do not use the words of the documentation. Search by exact words found the right page in the top 5 only 50% of the time. Search by embedding found it 83% of the time.

**The pieces.**

- `bge-small-en-v1.5`: the model. Small (about 130 MB), free, made by BAAI.
- FastEmbed: the Python library that runs the model on a normal CPU through ONNX Runtime. No GPU is needed.

**How you use it here.** `backend/app/embeddings.py`:

```python
embedder.embed_documents(["text of chunk 1", "text of chunk 2"])   # at ingest time
embedder.embed_query("How do I detect voicemail?")                 # at question time
```

Two details that interviewers like:

1. The query gets a prefix ("Represent this sentence for searching relevant passages: ") and the documents do not. The bge models were trained this way.
2. Every vector is scaled to length 1 (*normalised*). Then "angle between vectors" and "distance between vectors" give the same ranking, and the database can use cosine distance.

**What breaks without it.** Search falls back to word matching, and most natural questions miss.

**Account needed?** No. The model runs on your laptop. It was downloaded once from Hugging Face (a public download, no login). No text is sent to any company for search. This is a privacy point you can state.

**Interview question.** "Why a local model and not the OpenAI embedding API?" Answer: no cost per query, no extra network delay (embedding a question takes about 7 ms), and no user text leaves the server. The trade-off: a larger hosted model may rank better. I would test that with the evaluation set before changing.

---

## 4. pgvector (the vector database)

**What it is.** An extension that teaches Postgres a new column type, `vector`, and a new question: "which rows are nearest to this vector?"

**Why this project needs it.** Without it you would compare the question's 384 numbers against all 8,160 chunks yourself in Python on every question. pgvector does it inside the database and can use an index.

**How you use it here.** From `schema.sql` and `retrieval.py`:

```sql
embedding vector(384) NOT NULL                                  -- the column
CREATE INDEX ... USING hnsw (embedding vector_cosine_ops);      -- the index
SELECT id FROM chunks ORDER BY embedding <=> %s LIMIT 30;       -- the search
```

`<=>` means "cosine distance". Smaller is closer. `ORDER BY ... LIMIT 30` returns the 30 nearest chunks.

**HNSW.** The index type. It builds a graph where each vector is linked to its neighbours, and a search walks the graph instead of checking every row. It is *approximate*: very rarely it misses a true nearest neighbour, and in return it is fast even with millions of rows. At 8,160 rows an exact scan would also be fast; the index is there so the design still works when the corpus grows.

**What breaks without it.** The `vector` column type does not exist, so the schema fails to load.

**Account needed?** No. I installed it with `brew install pgvector`.

**Interview question.** "What is the difference between exact and approximate nearest-neighbour search?" Answer: exact compares against every row and is always right but slow at scale. Approximate (HNSW, IVFFlat) uses an index, is much faster, and can miss a small share of true neighbours. You tune the trade-off between speed and recall.

---

## 5. Chunking

**What it is.** Cutting each document into smaller pieces before embedding. It is not a library. I wrote it: `backend/app/ingest/chunk.py`, about 150 lines.

**Why this project needs it.** Three reasons.

1. An embedding of a whole long page is a blur of many topics, so it matches nothing well.
2. The LLM has a limited input size and you pay per word. Five small pieces are cheaper and clearer than five whole pages.
3. A citation to a section is more useful than a citation to a 3,000-word page.

**The rules I chose.**

- Split at headings (`##`, `###`). A chunk never mixes two sections.
- If a section is longer than 1,600 characters, split it at paragraph breaks, with a 200-character overlap so a sentence at the boundary is not lost.
- Never cut inside a fenced code block.
- Attach the *heading path* to every chunk: "Voicemail Detection > Setup > Parameters". The path is embedded together with the text.
- Clean the MDX: remove `import` lines and layout tags, but keep the text inside them.

**How you use it here.**

```python
title, chunks = chunk_page(raw_text, fallback_title="My Page")
chunks[0].heading             # "Voicemail Detection > Setup"
chunks[0].text_for_embedding  # heading path + blank line + content
```

**What breaks without it.** Retrieval quality. This is the step that most often decides whether a RAG system is good or bad, and it gets the least attention in tutorials.

**Interview question.** "How did you choose the chunk size?" Honest answer: I started with 1,600 characters because it holds one doc section with a code sample, and I split at headings first so most chunks are natural sections (average 666 characters). I have not yet swept the size against the evaluation set. That is a known next step.

---

## 6. RAG and the LLM (Groq)

**What it is.** An LLM (large language model) writes text. Alone, it answers from what it memorised in training, and it invents details when it does not know. RAG (retrieval-augmented generation) fixes this: first *retrieve* the relevant text, then give that text to the LLM and tell it to answer only from it.

A simple way to say it: a closed-book exam against an open-book exam.

**Why this project needs it.** The answer must be right for *this* product and *this* version of the docs, and the user must be able to check it. RAG gives both: fresh facts, and a source for each one.

**Groq.** A company that runs open models (here gpt-oss-120b, an open-weight model) very fast. It is the same provider as in your voice receptionist. The model name is one setting (`CHAT_MODEL`), so another model can be swapped in.

**How you use it here.** The rules are in the system prompt in `backend/app/agent.py`:

- Call `search_docs` first. Never answer from memory.
- Cite each fact as `[1]`, `[2]`.
- If the results do not contain the answer, reply exactly "I could not find this in the documentation."

That exact sentence is important. The code looks for it and logs the turn as *unanswered*. So a refusal becomes data, not just a sentence.

**What breaks without it.** Without the LLM you still have a search engine (the `/search` endpoint works with no key). You lose the written answer.

**Account needed?** **Yes, this is the one account you need.** A free Groq key from console.groq.com, placed in `.env` as `GROQ_API_KEY`. I did not create it and I do not handle keys. Until it is there, the agent has only been tested with a scripted stand-in.

**Interview question.** "How do you stop the model from making things up?" Answer: three layers. The prompt allows only facts from retrieved text. Every fact must carry a citation that the UI turns into a link, so a wrong claim is easy to see. And "not found" is a defined outcome that is logged and reviewed. I am also honest that this is not yet *measured*: an answer-level evaluation is the next piece of work.

---

## 7. LangGraph (the agent)

**What it is.** A library for writing an LLM program as a graph: boxes (*nodes*) that do work, and arrows (*edges*) that say what runs next. It comes from the LangChain team.

**What "agent" means here.** A plain RAG pipeline always does the same thing: search once, answer once. An agent lets the *model* decide the next step: which tool to call, with which words, and whether to call again.

**The graph in this project** (`build_graph` in `agent.py`):

```
START -> model -> did the model ask for a tool? -> yes -> tools -> back to model
                                                 -> no  -> END
```

- `model` node: sends the conversation to the LLM. The LLM replies with either an answer or a *tool call* ("please run search_docs with query = ...").
- `tools` node: runs the tool and adds the result to the conversation.
- The loop repeats until the LLM answers without a tool call.

**The two tools.**

- `search_docs(query)`: runs retrieval, returns numbered passages.
- `query_analytics(sql)`: runs a checked, read-only SQL query on the usage tables.

**Why this project needs it.** Two real cases a fixed pipeline cannot handle: (1) the first search is off topic and the model should try other words; (2) the question is about usage data, so a docs search would be wasted.

**What breaks without it.** You could write the loop by hand in about 40 lines. LangGraph gives you the loop, streaming of each step, a step limit (`recursion_limit`), and a structure other engineers recognise.

**A safety detail.** A model can call tools forever. The graph has a step limit, and a test (`test_a_model_that_never_stops_calling_tools_is_cut_off`) proves it stops.

**Account needed?** No. It is a library.

**Interview question.** "What is the difference between a chain and an agent?" Answer: in a chain the developer fixes the order of steps. In an agent the model chooses the steps at run time. Agents are more flexible and less predictable, so they need limits, logging and tests.

---

## 8. FastAPI and streaming

**What it is.** A Python library for building a web API: a program that listens for HTTP requests and sends back data.

**Why this project needs it.** The browser cannot run Python or reach the database. FastAPI is the door between the web page and everything else.

**The five endpoints** (`backend/app/api.py`):

| Endpoint | Purpose |
|---|---|
| `POST /chat` | Ask a question; the answer is streamed |
| `POST /search` | Retrieval only, no LLM |
| `POST /feedback` | Helpful / not helpful |
| `GET /analytics` | Numbers for the dashboard |
| `GET /health` | "Am I alive, and how big is the corpus?" |

**Streaming (Server-Sent Events).** A normal request waits and then returns everything at once. An LLM answer can take several seconds. With SSE the server keeps the connection open and sends small events as they happen:

```
data: {"type": "tool", "name": "search_docs", "args": {"query": "voicemail detection"}}
data: {"type": "token", "text": "Use"}
data: {"type": "token", "text": " the"}
data: {"type": "done", "answer": "...", "sources": [...], "latency_ms": 2100}
```

The page shows "Searching the docs..." and then the words as they arrive. The total time is the same; it *feels* much faster. You know this idea already: it is the same as streaming STT, LLM and TTS in a voice agent.

**Validation.** Each request body is a Pydantic model. A question longer than 2,000 characters, or a feedback value other than 1 or -1, is rejected with a clear error before any code runs.

**How you use it here.**

```bash
uv run uvicorn app.api:app --port 8000
curl localhost:8000/health
open http://localhost:8000/docs      # FastAPI builds this test page for you
```

**What breaks without it.** No web page, no way for anything outside Python to use the agent.

**Account needed?** No.

**Interview question.** "Why Server-Sent Events and not WebSockets?" Answer: the data flows one way, server to browser. SSE is plain HTTP, simpler, and passes through proxies easily. WebSockets are for two-way traffic, such as audio.

---

## 9. Next.js, React and TypeScript

**What they are.**

- **React**: a library for building a web page out of components. When the data changes, React updates the screen.
- **TypeScript**: JavaScript with types. You declare what shape each piece of data has, and mistakes are caught before the code runs.
- **Next.js**: a framework around React. It provides pages by folder name, a development server and a production build.

**Why this project needs it.** A person needs a screen. Also, full-stack job postings ask for exactly these three names.

**The files.**

| File | Purpose |
|---|---|
| `frontend/app/page.tsx` | The chat page (`/`) |
| `frontend/app/analytics/page.tsx` | The dashboard (`/analytics`) |
| `frontend/components/Chat.tsx` | The chat logic: send, receive stream, show sources, feedback |
| `frontend/lib/api.ts` | Typed functions that call the backend |

**Where TypeScript earns its place.** The backend sends five kinds of event. `api.ts` declares them as one type, `ChatEvent`. If the code handles a `token` event and tries to read a field that only `done` events have, the editor shows an error at once.

**How you use it here.**

```bash
cd frontend
npm install
npm run dev        # http://localhost:3000, reloads when you save a file
npm run build      # production build; also type-checks
```

**What breaks without it.** The project still works through `curl` and the `/docs` page. You lose the product a non-engineer can use.

**Account needed?** No. Node was already installed.

**Interview question.** "How does the page show the answer word by word?" Answer: `fetch` returns a stream. The code reads it in pieces, splits on blank lines to find complete events, parses each as JSON, and appends `token` text to the last message in React state. React re-draws that message.

---

## 10. Evaluation

**What it is.** A fixed set of test questions with known right answers, and a script that scores the system against them. Not a library; I wrote it (`backend/evals/`).

**Why this project needs it.** Without numbers, every change is a guess. With numbers, I found that two popular "improvements" made this system worse. That finding is the most valuable part of the project, and it exists only because the evaluation was built first.

**The set.** 60 questions in `retrieval_questions.jsonl`. Each lists the page or pages that hold the answer:

```json
{"id": "q003", "question": "How can I tell if an outbound call reached an answering machine instead of a person?",
 "gold_paths": ["pipecat/fundamentals/voicemail"]}
```

**The scores.**

- **hit@5**: in what share of questions is a correct page among the first 5 results? (83%)
- **hit@1**: in what share is the *first* result correct? (58%)
- **MRR**: mean reciprocal rank. First place scores 1, second 1/2, third 1/3. Averaged over all questions. (0.69)
- **Latency p50 and p95**: the middle time, and the time that 95% of searches beat.

**How you use it here.**

```bash
uv run python -m evals.run_retrieval                  # print the table
uv run python -m evals.run_retrieval --save           # also save a result file
uv run python -m evals.run_retrieval --min-hit5 0.80  # fail if below the gate
```

**What breaks without it.** Nothing breaks, and that is the danger. The system would run and you would not know if it was good.

**Weak points you must state yourself.** One person wrote the questions and the labels. 60 is a small number (about plus or minus 10 points of uncertainty). It measures only whether the right *page* was found, not whether the final *answer* is correct.

**Interview question.** "How do you know your RAG system is good?" Answer with the numbers, then the weak points, then the next step (answer-level evaluation). Stating the limits yourself is what makes the numbers believable.

---

## 11. sqlglot and the SQL guard

**What it is.** `sqlglot` is a library that reads a SQL query and turns it into a tree you can inspect: "this is a SELECT, it reads these tables, it calls these functions."

**Why this project needs it.** The `query_analytics` tool lets the LLM write SQL. That text must be treated as untrusted, like input from a stranger. A model could write `DELETE FROM turns`, by mistake or because a user asked it to.

**The four layers** (`backend/app/sqltool.py`):

1. The text must parse as exactly **one** statement, and it must be a `SELECT`.
2. It may read only four relations: `daily_metrics`, `v_questions`, `v_cited_pages`, `v_tool_usage`. The raw tables are not on the list.
3. A `LIMIT 50` is added if missing, and a larger limit is cut down.
4. The query runs in a **read-only transaction** with a 3-second timeout.

Layers 1 to 3 are checks I wrote, and my checks could have a gap. Layer 4 is enforced by Postgres itself. This idea is called *defence in depth*: never depend on one check.

**How you use it here.**

```python
validate("SELECT * FROM v_tool_usage")     # returns the query with LIMIT 50 added
validate("DELETE FROM turns")              # raises UnsafeQuery
```

The test file tries nine attacks, including two statements in one string, a system table, a file-reading function, and a `DELETE` hidden inside a `WITH` clause. All nine are rejected.

**What breaks without it.** The feature would be unsafe to ship.

**Interview question.** "Is letting an LLM write SQL safe?" Answer: not by default. Treat it as user input, allow only reads on an allow-list of views, and let the database enforce read-only as the last layer. In a real deployment I would also use a separate database user that has only `SELECT` rights on those views.

---

## 12. Docker and Docker Compose

**Status: written, not yet run. Your Mac has no Docker. Do not put this on your resume until you have run it.**

**What it is.** Docker packs a program together with everything it needs (the right Python, the packages, the model file) into an *image*. A running image is a *container*. The same image runs the same way on your laptop, a colleague's laptop and a server.

**Docker Compose** starts several containers together from one file. Here: the database, the API and the web page.

**Why this project needs it.** To run the project today you need Postgres, pgvector, Python 3.12, uv, Node and a model download. With Docker, another person needs one command.

**The files.**

- `backend/Dockerfile`: the recipe for the API image. Two choices to notice: dependencies are installed *before* the code is copied (so a code change does not reinstall 80 packages), and the embedding model is downloaded *while building* (so the container starts fast and needs no internet).
- `frontend/Dockerfile`: two stages. The first builds the site, the second holds only what is needed to run it. The final image is smaller.
- `docker-compose.yml`: the three services and how they connect.

**How you will use it.**

```bash
docker compose up --build
docker compose run --rm api uv run --no-sync python -m app.ingest.run
```

**What breaks without it.** Nothing on your machine. Deployment and sharing become harder.

**Account needed?** No account. You need to install Docker Desktop or OrbStack.

**Interview question.** "What is the difference between an image and a container?" Answer: an image is the packed, read-only template. A container is one running copy of it.

---

## 13. Kubernetes

**Status: written, not yet run.**

**What it is.** A system that runs containers on a group of machines and keeps them in the state you described. You write "I want 2 copies of the API". If one crashes, Kubernetes starts another.

**Why this project has it.** For a project this small it is more than needed, and you should say so if asked. It is here because many job postings ask for it and because the project has real work for it: more than one copy of the API, a database that must keep its data, and a nightly job.

**What is in `deploy/k8s/app.yaml`.**

| Object | Plain meaning |
|---|---|
| Deployment (api, 2 replicas) | Keep two copies of the API running |
| Deployment (web) | Keep the web page running |
| StatefulSet (db) | Run Postgres and keep its disk when it restarts |
| Service | A stable name (`db`, `api`, `web`) so containers can find each other |
| ConfigMap | Settings that are not secret |
| Secret | The Groq key and the database password, kept out of the file |
| CronJob | Every night: re-ingest changed docs, rebuild the metrics |
| Probes | Kubernetes calls `/health`; a copy that does not answer gets no traffic or is restarted |

**How you will use it.** `kind` runs a small Kubernetes cluster inside Docker on your laptop. The steps are in `deploy/README.md`.

**What breaks without it.** Nothing for one user on one machine.

**Interview question.** "Why is the database a StatefulSet and the API a Deployment?" Answer: API copies are interchangeable and keep no data, so any copy can be replaced. The database owns a disk that must follow it across restarts; a StatefulSet gives it a stable name and its own persistent volume.

---

## 14. GitHub Actions (CI/CD)

**Status: written, not yet run. It runs the first time the code is pushed to GitHub.**

**What it is.** CI means *continuous integration*: on every code change, a clean machine automatically installs the project and runs the checks. GitHub Actions is GitHub's service for this.

**What `.github/workflows/ci.yml` does.** Four jobs:

1. **backend**: start a Postgres with pgvector, run the linter, the format check and the 34 tests.
2. **retrieval-eval**: ingest the real docs and run the evaluation with `--min-hit5 0.80`. If a change lowers retrieval quality below 80%, the build fails.
3. **frontend**: lint, type-check and build the web page.
4. **images**: build both Docker images.

Job 2 is the unusual one. Most projects test that the code *runs*. This one also tests that the answers are still *good*. In interviews, call it an "evaluation gate in CI".

**What breaks without it.** Nothing at once. Over time, someone merges a change that breaks a test or lowers quality, and nobody notices.

**Account needed?** A GitHub account, which you have. Note: the account signed in on this Mac is `ashviths-spec`, which your earlier review linked to your work email. Decide which account this project belongs to before you push.

**Interview question.** "What would you add to make this CD as well?" Answer: after the checks pass on the main branch, push the images to a registry and apply the manifests to the cluster.

---

## 15. The problems, in detail

### Problem 1: chunks lost their context

**What I saw.** A section in the docs often reads like this: "Set this to `True` to enable it. Defaults to `False`." The section does not say *what* it enables. The heading above it does.

**Why it matters.** The embedding is made from the text. If the text never names the feature, the embedding cannot match a question about that feature.

**The fix.** Each chunk stores its heading path, and the path is put in front of the text before embedding: "Interruptions > Configuration" plus the body. The path is also shown to the LLM and to the user as the source name.

### Problem 2: one chunk was 32,227 characters

**What I saw.** After the first ingest I asked the database for the longest chunk. It was 32,227 characters; the average was 666.

**Why.** My rule "never cut a code block" met a page with one huge code sample.

**Why it matters.** The embedding model reads only about the first 500 words, so most of that chunk was invisible to search. It would also flood the LLM's input.

**The fix.** A block more than twice the size limit is cut at line breaks. The longest chunk is now 3,382 characters. The lesson: after any data step, look at the extremes (longest, shortest, empty), not only the average.

### Problem 3: a `#` inside code looked like a heading

**What I saw.** Python comments start with `#`, and Markdown headings start with `#`. A comment such as `## not a heading` inside a code block would start a new section in the middle of the code.

**The fix.** The splitter tracks whether it is inside a fenced block and ignores heading marks there. A test covers this exact case.

### Problem 4: hybrid search made results worse

**What I expected.** "Hybrid search" (meaning-match plus word-match) is common advice, so I built it first, with Reciprocal Rank Fusion to merge the two result lists.

**What the numbers said.** Right page in the top 5: vector only 83%, hybrid 70%, keyword only 50%.

**Why.** The questions are in user language. A question such as "my bot keeps talking when the caller starts speaking" contains the words *bot*, *talking*, *caller*, *speaking*. Those words are on hundreds of pages. The keyword list filled up with wrong pages, and the fusion pushed them above correct pages from the vector list.

**What I tried before giving up.** I lowered the weight of the keyword list in steps from 1.0 to 0.1, and shortened it from 30 to 5 results. No setting beat vector only.

**The decision.** Vector is the default. Hybrid stays in the code as an option, with the result written down. Hybrid is likely to help with a different kind of question: exact names such as `VoicemailDetector` or error codes. My question set has few of those. That is a limit of my test, and a good thing to say aloud.

### Problem 5: the reranker also made results worse

**What it is.** A second, slower model that re-reads the top 15 results together with the question and re-orders them.

**The numbers.** First result correct: 55% with the reranker, 58% without. Extra time: about 480 ms per question.

**The decision.** Not used. The small general-purpose reranker I tested was trained on web search data, not developer docs. A larger one may do better; my first attempt at testing a larger one was too slow on a laptop CPU to finish.

### Problem 6: SQL written by an LLM

Covered in section 11. The short form: four layers, the last one enforced by the database.

### Problem 7: an agent can loop forever

A model can keep asking for tools. Each loop costs money and time. The graph has a step limit, the prompt allows at most 3 searches, and a test proves the limit stops a model that never answers.

### Problem 8: tests that need a paid key do not get run

If a test needs a real LLM, it is slow, costs money, and gives a different result each time. So tests use two stand-ins: a *scripted model* that returns prepared messages, and a *fake embedder* that turns words into numbers with a simple hash. All 34 tests run in about 2 seconds with no network. The cost: these tests prove the plumbing, not the quality of a real model's answers. That is what the evaluation is for.

### Problems that are still open

- The first result is right only 58% of the time.
- Answer quality is not measured at all.
- The agent has never run with a real LLM.
- The API has no login and no rate limit. Anyone who can reach it can spend your Groq credit.
- Docker, Kubernetes and CI have never been run.

---

## 16. One question, from start to finish

The question: **"How can I tell if an outbound call reached an answering machine instead of a person?"**

Notice that the question does not contain the word "voicemail".

Steps 1 to 4 and 7 below are real output from this machine. Steps 5, 6 and 8 need the Groq key and have not run yet; they describe what the code does.

**Step 1. The browser sends the question.** `Chat.tsx` calls `streamChat` in `lib/api.ts`, which sends:

```
POST http://localhost:8000/chat
{"question": "How can I tell if an outbound call reached ...", "conversation_id": null, "history": []}
```

**Step 2. FastAPI checks it.** `api.py` checks the shape (text present, under 2,000 characters) and starts a streaming response.

**Step 3. A log row is created.** `UsageLog` in `analytics.py` inserts a row into `turns` with the question. The row gets an id.

**Step 4. The agent starts.** `stream_answer` in `agent.py` builds the message list: the system prompt with the rules, then the question. LangGraph runs the `model` node.

**Step 5. The model asks for a tool.** It does not answer. It replies with a tool call, something like `search_docs(query="detect voicemail on outbound call")`. The browser receives a `tool` event and shows "Searching the docs...".

**Step 6. The search runs** (`retrieval.py`):

- The query becomes 384 numbers. Real output: the first five were `[-0.044, -0.028, -0.014, -0.008, 0.026]`. Time: 6.7 ms.
- Postgres returns the nearest chunks by cosine distance. Time for the whole search: 15 ms.

**Step 7. The results.** Real output for this question:

| # | Chunk | Page |
|---|---|---|
| 1 | Voicemail Detection > Overview | pipecat/fundamentals/voicemail |
| 2 | Voicemail Detection | pipecat/fundamentals/voicemail |
| 3 | VoicemailDetector > Overview | api-reference/server/extensions/voicemail |
| 4 | Voicemail Detection > Detecting a Conversation | pipecat/fundamentals/voicemail |
| 5 | didlogic Frame Serializer > ... outbound call to be answered | api-reference/.../serializers/didlogic |

The first chunk begins: "When a bot places an outbound call, it needs to know who picked up. A person expects a quick, natural reply. A voicemail greeting should be listened to in full... `VoicemailDetector` makes that call."

The question said "answering machine". The docs say "voicemail". Word search would have struggled; meaning search put the right page first. Result 5 is a weaker match, which is normal.

**Step 8. The model writes the answer.** The five passages go back to the model, numbered. It writes an answer from them, with markers such as `[1]` after each fact. The words stream to the browser as `token` events.

**Step 9. The turn is closed.** The code finds which numbers the answer cited, saves them to `citations`, and updates the `turns` row with the answer, the total time, the search time and the token counts. If the answer contains "I could not find this in the documentation", the row is marked unanswered.

**Step 10. The browser shows the result.** A `done` event arrives with the sources. Each `[1]` becomes a green link to the docs page. Under the answer: the time taken, and Helpful / Not helpful buttons.

**Step 11. Later, on the dashboard.** `/analytics` rebuilds the daily numbers and shows that one more question was answered, which page was cited, and how long it took.

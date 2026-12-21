-- Schema for the docs support agent. Idempotent: safe to run on every start.
CREATE EXTENSION IF NOT EXISTS vector;

-- One row per documentation page.
CREATE TABLE IF NOT EXISTS documents (
    id          BIGSERIAL PRIMARY KEY,
    path        TEXT NOT NULL UNIQUE,          -- path inside the docs repository
    url         TEXT NOT NULL,
    title       TEXT NOT NULL,
    section     TEXT NOT NULL,                 -- first path segment, e.g. "pipecat"
    content_sha TEXT NOT NULL,                 -- hash of the page text; unchanged pages are skipped
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- One row per chunk. ``embedding`` is L2-normalised, so cosine distance applies.
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    document_id BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    ordinal     INT NOT NULL,
    heading     TEXT NOT NULL,                 -- "Page title > H2 > H3"
    content     TEXT NOT NULL,
    embedding   vector(384) NOT NULL,
    tsv         tsvector GENERATED ALWAYS AS (
                    setweight(to_tsvector('english', heading), 'A') ||
                    setweight(to_tsvector('english', content), 'B')) STORED,
    UNIQUE (document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_gin ON chunks USING gin (tsv);

-- Usage log: one row per question, one row per tool call.
CREATE TABLE IF NOT EXISTS conversations (
    id         UUID PRIMARY KEY,
    started_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS turns (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    asked_at        TIMESTAMPTZ NOT NULL DEFAULT now(),
    question        TEXT NOT NULL,
    answer          TEXT NOT NULL DEFAULT '',
    answered        BOOLEAN NOT NULL DEFAULT FALSE,  -- FALSE when the agent said the docs do not cover it
    latency_ms      INT,
    retrieval_ms    INT,
    prompt_tokens   INT,
    output_tokens   INT,
    feedback        SMALLINT,                        -- +1 / -1 from the user, NULL if none
    error           TEXT                             -- exception name when the turn failed, else NULL
);
ALTER TABLE turns ADD COLUMN IF NOT EXISTS error TEXT;

CREATE TABLE IF NOT EXISTS tool_calls (
    id        BIGSERIAL PRIMARY KEY,
    turn_id   BIGINT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    tool      TEXT NOT NULL,
    arguments JSONB NOT NULL,
    took_ms   INT NOT NULL,
    ok        BOOLEAN NOT NULL
);

CREATE TABLE IF NOT EXISTS citations (
    turn_id  BIGINT NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    chunk_id BIGINT NOT NULL REFERENCES chunks(id) ON DELETE CASCADE,
    rank     INT NOT NULL,
    PRIMARY KEY (turn_id, chunk_id)
);

-- Daily rollup, rebuilt by ``python -m app.analytics``. The dashboard and the
-- SQL tool read from here and from the views below, never from raw tables.
CREATE TABLE IF NOT EXISTS daily_metrics (
    day            DATE PRIMARY KEY,
    questions      INT NOT NULL,
    answered       INT NOT NULL,
    unanswered     INT NOT NULL,
    p50_latency_ms INT,
    p95_latency_ms INT,
    thumbs_up      INT NOT NULL,
    thumbs_down    INT NOT NULL
);

CREATE OR REPLACE VIEW v_questions AS
SELECT t.id AS turn_id, t.asked_at, t.question, t.answered, t.latency_ms, t.retrieval_ms, t.feedback
FROM turns t
WHERE t.error IS NULL AND t.answer <> '';   -- failed and unfinished turns are not questions

CREATE OR REPLACE VIEW v_cited_pages AS
SELECT d.section, d.title, d.url, count(*) AS times_cited
FROM citations c JOIN chunks ch ON ch.id = c.chunk_id JOIN documents d ON d.id = ch.document_id
GROUP BY d.section, d.title, d.url;

CREATE OR REPLACE VIEW v_tool_usage AS
SELECT tool, count(*) AS calls, round(avg(took_ms)) AS avg_ms, sum((NOT ok)::int) AS failures
FROM tool_calls GROUP BY tool;

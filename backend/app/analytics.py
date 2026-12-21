"""Usage log and the daily rollup.

``UsageLog`` writes one row per question, tool call and citation while the agent
runs. ``rebuild_daily_metrics`` is the batch step: it aggregates the raw rows
into ``daily_metrics``. Run it with ``python -m app.analytics`` (a Kubernetes
CronJob does this in the deployed setup).
"""

from __future__ import annotations

import json
import uuid

from app import db

ROLLUP_SQL = """
INSERT INTO daily_metrics (day, questions, answered, unanswered, p50_latency_ms, p95_latency_ms, thumbs_up, thumbs_down)
SELECT asked_at::date,
       count(*),
       count(*) FILTER (WHERE answered),
       count(*) FILTER (WHERE NOT answered),
       percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)::int,
       percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::int,
       count(*) FILTER (WHERE feedback = 1),
       count(*) FILTER (WHERE feedback = -1)
FROM turns WHERE error IS NULL AND answer <> '' GROUP BY 1
ON CONFLICT (day) DO UPDATE SET
    questions = EXCLUDED.questions, answered = EXCLUDED.answered, unanswered = EXCLUDED.unanswered,
    p50_latency_ms = EXCLUDED.p50_latency_ms, p95_latency_ms = EXCLUDED.p95_latency_ms,
    thumbs_up = EXCLUDED.thumbs_up, thumbs_down = EXCLUDED.thumbs_down
"""


class UsageLog:
    """Writes the usage rows for one question."""

    def __init__(self, conversation_id: str | None, question: str):
        self.conversation_id = conversation_id or str(uuid.uuid4())
        with db.pool().connection() as conn:
            conn.execute("INSERT INTO conversations (id) VALUES (%s) ON CONFLICT DO NOTHING", (self.conversation_id,))
            self.turn_id: int = conn.execute(
                "INSERT INTO turns (conversation_id, question) VALUES (%s, %s) RETURNING id",
                (self.conversation_id, question),
            ).fetchone()["id"]

    def tool_call(self, tool: str, arguments: dict, took_ms: float, ok: bool) -> None:
        with db.pool().connection() as conn:
            conn.execute(
                "INSERT INTO tool_calls (turn_id, tool, arguments, took_ms, ok) VALUES (%s, %s, %s, %s, %s)",
                (self.turn_id, tool, json.dumps(arguments), round(took_ms), ok),
            )

    def citations(self, chunk_ids: list[int]) -> None:
        with db.pool().connection() as conn, conn.cursor() as cur:
            cur.executemany(
                "INSERT INTO citations (turn_id, chunk_id, rank) VALUES (%s, %s, %s) ON CONFLICT DO NOTHING",
                [(self.turn_id, cid, rank) for rank, cid in enumerate(chunk_ids, start=1)],
            )

    def finish(
        self,
        *,
        answer: str,
        answered: bool,
        latency_ms: float,
        retrieval_ms: float | None,
        prompt_tokens: int | None,
        output_tokens: int | None,
    ) -> None:
        with db.pool().connection() as conn:
            conn.execute(
                """UPDATE turns SET answer = %s, answered = %s, latency_ms = %s, retrieval_ms = %s,
                       prompt_tokens = %s, output_tokens = %s WHERE id = %s""",
                (
                    answer,
                    answered,
                    round(latency_ms),
                    None if retrieval_ms is None else round(retrieval_ms),
                    prompt_tokens,
                    output_tokens,
                    self.turn_id,
                ),
            )

    def fail(self, error: str, latency_ms: float) -> None:
        with db.pool().connection() as conn:
            conn.execute(
                "UPDATE turns SET error = %s, latency_ms = %s WHERE id = %s", (error, round(latency_ms), self.turn_id)
            )


def set_feedback(turn_id: int, value: int) -> bool:
    if value not in (-1, 1):
        raise ValueError("feedback must be 1 or -1")
    with db.pool().connection() as conn:
        return conn.execute("UPDATE turns SET feedback = %s WHERE id = %s", (value, turn_id)).rowcount == 1


def rebuild_daily_metrics() -> int:
    with db.pool().connection() as conn:
        return conn.execute(ROLLUP_SQL).rowcount


def summary() -> dict:
    """Numbers for the dashboard."""
    with db.pool().connection() as conn:
        totals = conn.execute(
            """SELECT count(*) AS questions, count(*) FILTER (WHERE answered) AS answered,
                      percentile_cont(0.5) WITHIN GROUP (ORDER BY latency_ms)::int AS p50_latency_ms,
                      percentile_cont(0.95) WITHIN GROUP (ORDER BY latency_ms)::int AS p95_latency_ms,
                      count(*) FILTER (WHERE feedback = 1) AS thumbs_up,
                      count(*) FILTER (WHERE feedback = -1) AS thumbs_down
               FROM turns WHERE error IS NULL AND answer <> ''"""
        ).fetchone()
        daily = conn.execute("SELECT * FROM daily_metrics ORDER BY day DESC LIMIT 30").fetchall()
        pages = conn.execute("SELECT * FROM v_cited_pages ORDER BY times_cited DESC LIMIT 10").fetchall()
        tools = conn.execute("SELECT * FROM v_tool_usage ORDER BY calls DESC").fetchall()
        unanswered = conn.execute(
            "SELECT question, asked_at FROM turns WHERE NOT answered AND error IS NULL AND answer <> '' "
            "ORDER BY asked_at DESC LIMIT 10"
        ).fetchall()
        corpus = conn.execute(
            "SELECT (SELECT count(*) FROM documents) AS pages, (SELECT count(*) FROM chunks) AS chunks"
        ).fetchone()
    return {
        "totals": totals,
        "daily": daily,
        "top_pages": pages,
        "tools": tools,
        "unanswered": unanswered,
        "corpus": corpus,
    }


if __name__ == "__main__":
    db.ensure_schema()
    try:
        print({"days_written": rebuild_daily_metrics()})
    finally:
        db.close()

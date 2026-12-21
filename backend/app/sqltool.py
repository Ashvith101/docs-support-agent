"""Read-only SQL for the "ask your data" tool.

The LLM writes the SQL, so the query is treated as untrusted input:

1. It must parse as exactly one ``SELECT`` statement (sqlglot, Postgres dialect).
2. It may read only the relations in ``ALLOWED`` (a rollup table and three views).
   Raw tables with question text or answers are not reachable.
3. A ``LIMIT`` is added if missing, and capped.
4. It runs in a ``READ ONLY`` transaction with a statement timeout.

Layers 1-3 are checks on the text. Layer 4 is enforced by Postgres and still
holds if a check has a gap.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from app import db

ALLOWED = {"daily_metrics", "v_questions", "v_cited_pages", "v_tool_usage"}
MAX_ROWS = 50
TIMEOUT_MS = 3000

SCHEMA_HINT = """Relations you may query (PostgreSQL):
daily_metrics(day date, questions int, answered int, unanswered int, p50_latency_ms int, p95_latency_ms int, thumbs_up int, thumbs_down int)
v_questions(turn_id bigint, asked_at timestamptz, question text, answered boolean, latency_ms int, retrieval_ms int, feedback smallint)
v_cited_pages(section text, title text, url text, times_cited bigint)
v_tool_usage(tool text, calls bigint, avg_ms numeric, failures bigint)"""


class UnsafeQuery(ValueError):
    """The query was rejected before it reached the database."""


def validate(sql: str) -> str:
    """Return a safe form of ``sql`` or raise ``UnsafeQuery``."""
    try:
        statements = [s for s in sqlglot.parse(sql, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as err:
        raise UnsafeQuery(f"could not parse the query: {err}") from err
    if len(statements) != 1:
        raise UnsafeQuery("exactly one statement is allowed")
    tree = statements[0]
    if not isinstance(tree, exp.Select | exp.Union):
        raise UnsafeQuery("only SELECT statements are allowed")
    forbidden = (exp.Insert, exp.Update, exp.Delete, exp.Drop, exp.Create, exp.Alter, exp.Command, exp.Into)
    if any(tree.find(node) for node in forbidden):
        raise UnsafeQuery("the query must not change data")
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    for table in tree.find_all(exp.Table):
        name = table.name.lower()
        if table.db or (name not in ALLOWED and name not in cte_names):
            raise UnsafeQuery(f"relation not allowed: {table.sql()}")
    for func in tree.find_all(exp.Anonymous):
        raise UnsafeQuery(f"function not allowed: {func.name}")
    limit = tree.args.get("limit")
    current = int(limit.expression.name) if limit is not None and limit.expression.is_int else None
    if current is None or current > MAX_ROWS:
        tree = tree.limit(MAX_ROWS)
    return tree.sql(dialect="postgres")


def run(sql: str) -> list[dict]:
    """Validate and run ``sql``. Returns at most ``MAX_ROWS`` rows."""
    safe = validate(sql)
    with db.pool().connection() as conn:
        with conn.transaction():
            conn.execute("SET TRANSACTION READ ONLY")
            conn.execute(f"SET LOCAL statement_timeout = {TIMEOUT_MS}")
            return [dict(row) for row in conn.execute(safe).fetchall()]

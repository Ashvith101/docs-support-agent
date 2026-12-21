"""Postgres access: one connection pool, schema bootstrap."""

from __future__ import annotations

from pathlib import Path

from pgvector.psycopg import register_vector
from psycopg import Connection
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.config import get_settings

SCHEMA = Path(__file__).with_name("schema.sql")
_pool: ConnectionPool | None = None


def _configure(conn: Connection) -> None:
    register_vector(conn)


def pool() -> ConnectionPool:
    """The process-wide pool. Created on first use."""
    global _pool
    if _pool is None:
        _pool = ConnectionPool(
            get_settings().database_url,
            min_size=1,
            max_size=8,
            kwargs={"row_factory": dict_row, "autocommit": True},
            configure=_configure,
            open=True,
        )
    return _pool


def ensure_schema() -> None:
    """Create the extension, tables, indexes and views if they do not exist."""
    # The vector type must exist before ``register_vector`` can run, so the
    # schema is applied on a plain connection outside the pool.
    with Connection.connect(get_settings().database_url, autocommit=True) as conn:
        conn.execute(SCHEMA.read_text())


def close() -> None:
    global _pool
    if _pool is not None:
        _pool.close()
        _pool = None

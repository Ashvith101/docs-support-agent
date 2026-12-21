"""Hybrid retrieval over the chunk table.

Two candidate lists are fetched from Postgres and merged:

* **vector**: nearest neighbours of the query embedding (pgvector, cosine distance)
* **keyword**: full-text match on heading and body (``tsvector`` + ``ts_rank_cd``)

They are merged with Reciprocal Rank Fusion (RRF): a chunk scores
``sum(1 / (k + rank))`` over the lists it appears in. RRF needs no score
calibration between the two methods, which is why it is used here.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from app import db
from app.config import get_settings
from app.embeddings import Embedder, get_embedder

Mode = Literal["pages", "hybrid", "vector", "keyword"]

VECTOR_SQL = """
SELECT c.id FROM chunks c ORDER BY c.embedding <=> %s LIMIT %s
"""

# websearch_to_tsquery ANDs the terms, which is too strict for a spoken-style
# question, so the terms are OR-ed and ranking decides.
KEYWORD_SQL = """
WITH q AS (
    SELECT to_tsquery('english', string_agg(lexeme, ' | ')) AS query
    FROM unnest(to_tsvector('english', %s))
)
SELECT c.id FROM chunks c, q
WHERE q.query IS NOT NULL AND c.tsv @@ q.query
ORDER BY ts_rank_cd(c.tsv, q.query, 32) DESC LIMIT %s
"""

PAGE_SQL = """
SELECT c.id, c.document_id, 1 - (c.embedding <=> %s) AS similarity
FROM chunks c ORDER BY c.embedding <=> %s LIMIT %s
"""

FETCH_SQL = """
SELECT c.id, c.heading, c.content, d.title, d.url, d.path, d.section
FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.id = ANY(%s)
"""


@dataclass(frozen=True)
class Hit:
    chunk_id: int
    score: float
    heading: str
    content: str
    title: str
    url: str
    path: str
    section: str


@dataclass(frozen=True)
class SearchResult:
    hits: list[Hit]
    took_ms: float


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion. Returns (id, score) pairs, best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


def rank_pages(
    rows: list[dict], *, extra_chunks: int, extra_weight: float, chunks_per_page: int, top_k: int
) -> list[tuple[int, float]]:
    """Rank whole pages, then pick chunks from the best pages.

    ``rows`` are (chunk id, document id, similarity), best first. A page that
    matches the question in several sections is a better answer than a page with
    one lucky chunk, so a page scores ``best + extra_weight * sum(next extra_chunks)``.
    Returns (chunk id, page score) pairs: up to ``chunks_per_page`` from the best
    page and one from each following page, ``top_k`` in total.
    """
    by_page: dict[int, list[tuple[int, float]]] = {}
    for row in rows:
        by_page.setdefault(row["document_id"], []).append((row["id"], float(row["similarity"])))
    scored = []
    for chunks in by_page.values():
        sims = [sim for _, sim in chunks]
        scored.append((sims[0] + extra_weight * sum(sims[1 : 1 + extra_chunks]), chunks))
    scored.sort(key=lambda item: -item[0])
    picked: list[tuple[int, float]] = []
    for position, (score, chunks) in enumerate(scored):
        # Only the best page gets several chunks; the others get one, so the
        # answer model still sees a spread of pages.
        for chunk_id, _ in chunks[: chunks_per_page if position == 0 else 1]:
            picked.append((chunk_id, score))
            if len(picked) == top_k:
                return picked
    return picked


def search(
    query: str, *, top_k: int | None = None, mode: Mode | None = None, embedder: Embedder | None = None
) -> SearchResult:
    """Return the ``top_k`` best chunks for ``query``."""
    settings = get_settings()
    top_k = top_k or settings.top_k
    mode = mode or settings.retrieval_mode  # type: ignore[assignment]
    n = settings.candidates_per_method
    started = time.perf_counter()
    rankings: list[list[int]] = []
    with db.pool().connection() as conn:
        if mode == "pages":
            vector = (embedder or get_embedder()).embed_query(query)
            rows = conn.execute(PAGE_SQL, (vector, vector, settings.page_candidates)).fetchall()
            fused = rank_pages(
                rows,
                extra_chunks=settings.page_extra_chunks,
                extra_weight=settings.page_extra_weight,
                chunks_per_page=settings.chunks_per_page,
                top_k=top_k,
            )
            return _hits(conn, fused, started)
        if mode in ("hybrid", "vector"):
            vector = (embedder or get_embedder()).embed_query(query)
            rankings.append([r["id"] for r in conn.execute(VECTOR_SQL, (vector, n))])
        if mode in ("hybrid", "keyword"):
            rankings.append([r["id"] for r in conn.execute(KEYWORD_SQL, (query, n))])
        fused = rrf(rankings, settings.rrf_k)[:top_k]
        return _hits(conn, fused, started)


def _hits(conn, fused: list[tuple[int, float]], started: float) -> SearchResult:
    rows = {r["id"]: r for r in conn.execute(FETCH_SQL, ([cid for cid, _ in fused],))}
    hits = [
        Hit(
            chunk_id=cid,
            score=round(score, 5),
            heading=rows[cid]["heading"],
            content=rows[cid]["content"],
            title=rows[cid]["title"],
            url=rows[cid]["url"],
            path=rows[cid]["path"],
            section=rows[cid]["section"],
        )
        for cid, score in fused
        if cid in rows
    ]
    return SearchResult(hits=hits, took_ms=round((time.perf_counter() - started) * 1000, 1))

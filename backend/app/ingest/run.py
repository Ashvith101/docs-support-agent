"""Ingestion pipeline: docs repository -> pages -> chunks -> embeddings -> Postgres.

Run with ``python -m app.ingest.run``. The run is incremental: a page whose text
hash is unchanged is skipped, a changed page is re-chunked, and a page that was
removed from the repository is deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import subprocess
import time
from pathlib import Path

from app import db
from app.config import Settings, get_settings
from app.embeddings import Embedder, get_embedder
from app.ingest.chunk import chunk_page

SKIP_DIRS = {"node_modules", "snippets", "images", "logo", "videos", "scripts", ".git"}
SKIP_FILES = {"README.md", "CONTRIBUTING.md", "CLAUDE.md", "STYLE.md"}


def fetch(settings: Settings) -> None:
    """Clone the docs repository, or pull if it is already present."""
    if (settings.docs_dir / ".git").exists():
        subprocess.run(["git", "-C", str(settings.docs_dir), "pull", "--ff-only", "-q"], check=True)
    else:
        settings.docs_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "-q", settings.docs_repo_url, str(settings.docs_dir)], check=True
        )


def find_pages(root: Path) -> list[Path]:
    pages = []
    for path in sorted(root.rglob("*.md*")):
        rel = path.relative_to(root)
        hidden = any(part.startswith(".") for part in rel.parts)
        if path.suffix not in {".md", ".mdx"} or hidden or set(rel.parts) & SKIP_DIRS or rel.name in SKIP_FILES:
            continue
        pages.append(path)
    return pages


def page_url(site: str, rel: Path) -> str:
    slug = rel.with_suffix("").as_posix()
    return f"{site.rstrip('/')}/{slug.removesuffix('/index')}"


def ingest(settings: Settings, embedder: Embedder, *, limit: int | None = None) -> dict[str, int]:
    db.ensure_schema()
    pages = find_pages(settings.docs_dir)[:limit]
    stats = {"pages": len(pages), "unchanged": 0, "updated": 0, "removed": 0, "chunks": 0}
    with db.pool().connection() as conn:
        known = {r["path"]: r["content_sha"] for r in conn.execute("SELECT path, content_sha FROM documents")}
        seen: set[str] = set()
        for path in pages:
            rel = path.relative_to(settings.docs_dir)
            raw = path.read_text(encoding="utf-8", errors="ignore")
            sha = hashlib.sha256(raw.encode()).hexdigest()
            seen.add(rel.as_posix())
            if known.get(rel.as_posix()) == sha:
                stats["unchanged"] += 1
                continue
            title, chunks = chunk_page(
                raw,
                fallback_title=rel.stem.replace("-", " ").title(),
                max_chars=settings.chunk_max_chars,
                overlap_chars=settings.chunk_overlap_chars,
            )
            if not chunks:
                continue
            vectors = embedder.embed_documents([c.text_for_embedding for c in chunks])
            with conn.transaction():
                doc_id = conn.execute(
                    """INSERT INTO documents (path, url, title, section, content_sha)
                       VALUES (%s, %s, %s, %s, %s)
                       ON CONFLICT (path) DO UPDATE SET url = EXCLUDED.url, title = EXCLUDED.title,
                           section = EXCLUDED.section, content_sha = EXCLUDED.content_sha, ingested_at = now()
                       RETURNING id""",
                    (rel.as_posix(), page_url(settings.docs_site_url, rel), title, rel.parts[0], sha),
                ).fetchone()["id"]
                conn.execute("DELETE FROM chunks WHERE document_id = %s", (doc_id,))
                with conn.cursor() as cur:
                    cur.executemany(
                        "INSERT INTO chunks (document_id, ordinal, heading, content, embedding) VALUES (%s, %s, %s, %s, %s)",
                        [(doc_id, c.ordinal, c.heading, c.content, v) for c, v in zip(chunks, vectors, strict=True)],
                    )
            stats["updated"] += 1
            stats["chunks"] += len(chunks)
        if limit is None:
            gone = [p for p in known if p not in seen]
            if gone:
                conn.execute("DELETE FROM documents WHERE path = ANY(%s)", (gone,))
            stats["removed"] = len(gone)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--no-fetch", action="store_true", help="use the docs already on disk")
    parser.add_argument("--limit", type=int, help="ingest only the first N pages (for a quick test)")
    args = parser.parse_args()
    settings = get_settings()
    if not args.no_fetch:
        fetch(settings)
    started = time.perf_counter()
    try:
        stats = ingest(settings, get_embedder(), limit=args.limit)
    finally:
        db.close()
    print({**stats, "seconds": round(time.perf_counter() - started, 1)})


if __name__ == "__main__":
    main()

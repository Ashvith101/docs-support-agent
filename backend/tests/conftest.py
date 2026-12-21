"""Fixtures. Tests marked ``db`` need a local Postgres with pgvector; they use
their own database (``TEST_DATABASE_URL``) and a deterministic fake embedder, so
no model is downloaded and no network call is made."""

from __future__ import annotations

import hashlib
import os
import re

import numpy as np
import psycopg
import pytest

from app import config, db, embeddings

TEST_DB = os.environ.get("TEST_DATABASE_URL", "postgresql://localhost:5432/docs_agent_test")
WORD = re.compile(r"[a-z0-9]+")


class FakeEmbedder:
    """Bag-of-words hashing into 384 dimensions. Similar word sets give similar vectors."""

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(384, dtype=np.float32)
        for word in WORD.findall(text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec

    def embed_documents(self, texts):
        return np.stack([self._one(t) for t in texts])

    def embed_query(self, text):
        return self._one(text)


@pytest.fixture
def fake_embedder(monkeypatch) -> FakeEmbedder:
    fake = FakeEmbedder()
    monkeypatch.setattr(embeddings, "get_embedder", lambda: fake)
    monkeypatch.setattr("app.retrieval.get_embedder", lambda: fake)
    return fake


@pytest.fixture
def test_db(monkeypatch, tmp_path):
    """An empty schema in the test database. Skips the test if Postgres is not reachable."""
    try:
        with psycopg.connect(TEST_DB, autocommit=True, connect_timeout=2) as conn:
            conn.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public;")
    except psycopg.OperationalError as err:
        pytest.skip(f"test database not reachable: {err}")
    monkeypatch.setenv("DATABASE_URL", TEST_DB)
    monkeypatch.setenv("DOCS_DIR", str(tmp_path / "docs"))
    monkeypatch.setenv("GROQ_API_KEY", "")
    config.get_settings.cache_clear()
    db.close()
    db.ensure_schema()
    yield TEST_DB
    db.close()
    config.get_settings.cache_clear()


PAGES = {
    "guides/interruptions.mdx": """---
title: Interruptions
description: Let the user cut in while the bot is speaking.
---

## How it works

When the user starts speaking, the bot stops its audio output and cancels the pending response.

## Configuration

Set `allow_interruptions=True` in the pipeline parameters to turn interruptions on.
""",
    "guides/recording.mdx": """---
title: Recording Audio
---

## AudioBufferProcessor

Add an audio buffer processor to the pipeline to capture the conversation audio and save it as a WAV file.
""",
    "reference/elevenlabs.mdx": """---
title: ElevenLabs
---

import { Card } from "x"

## Installation

Install the ElevenLabs text to speech service with the elevenlabs extra and set the ELEVENLABS_API_KEY variable.
""",
}


@pytest.fixture
def corpus(test_db, fake_embedder, tmp_path):
    """Three small pages, ingested with the fake embedder."""
    from app.ingest.run import ingest

    root = tmp_path / "docs"
    for rel, text in PAGES.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return ingest(config.get_settings(), fake_embedder)

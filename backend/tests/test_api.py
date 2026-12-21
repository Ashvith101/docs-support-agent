import json

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage

from tests.test_agent import scripted, tool_call


@pytest.fixture
def client(corpus):
    from app.api import create_app

    with TestClient(create_app()) as c:
        yield c


@pytest.mark.db
def test_health_reports_the_corpus(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["pages"] == 3 and body["llm_configured"] is False


@pytest.mark.db
def test_search_returns_ranked_hits(client):
    body = client.post("/search", json={"query": "ElevenLabs text to speech install", "mode": "hybrid"}).json()
    assert body["hits"][0]["path"] == "reference/elevenlabs.mdx" and body["took_ms"] >= 0


@pytest.mark.db
def test_chat_without_a_key_is_a_clear_503(client):
    assert client.post("/chat", json={"question": "hi"}).status_code == 503


@pytest.mark.db
def test_chat_streams_events_and_feedback_reaches_analytics(corpus, monkeypatch):
    from app import agent, config
    from app.api import create_app

    monkeypatch.setenv("GROQ_API_KEY", "test-key")
    config.get_settings.cache_clear()
    monkeypatch.setattr(
        agent,
        "default_model",
        lambda: scripted(
            tool_call("search_docs", query="interruptions"), AIMessage(content="Set allow_interruptions=True [1].")
        ),
    )
    with TestClient(create_app()) as client:
        response = client.post("/chat", json={"question": "How do I let the user cut in?"})
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
        done = events[-1]
        assert response.headers["content-type"].startswith("text/event-stream")
        assert done["type"] == "done" and done["sources"]
        assert client.post("/feedback", json={"turn_id": done["turn_id"], "value": 1}).json() == {"ok": True}
        assert client.post("/feedback", json={"turn_id": 999999, "value": 1}).status_code == 404
        summary = client.get("/analytics").json()
    assert summary["totals"]["questions"] == 1 and summary["totals"]["thumbs_up"] == 1
    assert summary["daily"][0]["questions"] == 1
    assert summary["top_pages"][0]["title"] == "Interruptions"
    assert summary["tools"][0]["tool"] == "search_docs"


@pytest.mark.db
def test_bad_input_is_rejected(client):
    assert client.post("/search", json={"query": ""}).status_code == 422
    assert client.post("/feedback", json={"turn_id": 1, "value": 5}).status_code == 422


def test_rate_limiter_blocks_after_the_limit_and_recovers():
    from app.api import RateLimiter

    limiter = RateLimiter(limit=2, window_secs=60)
    assert limiter.check("a", now=0) == 0 and limiter.check("a", now=1) == 0
    assert limiter.check("a", now=2) == 58  # blocked until the first call is 60 s old
    assert limiter.check("b", now=2) == 0  # another client is not affected
    assert limiter.check("a", now=61) == 0


@pytest.mark.db
def test_search_returns_429_with_retry_after_when_over_the_limit(corpus, monkeypatch):
    from app import config
    from app.api import create_app

    monkeypatch.setenv("SEARCH_RATE_PER_MIN", "2")
    config.get_settings.cache_clear()
    with TestClient(create_app()) as client:
        codes = [client.post("/search", json={"query": "audio"}).status_code for _ in range(3)]
        last = client.post("/search", json={"query": "audio"})
    assert codes == [200, 200, 429] and int(last.headers["retry-after"]) > 0

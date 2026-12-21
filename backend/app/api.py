"""HTTP API.

* ``POST /chat``        answer a question; the response is a Server-Sent Events stream
* ``POST /search``      retrieval only (no LLM), used by the UI's source preview and by tests
* ``POST /feedback``    thumbs up / down on an answer
* ``GET  /analytics``   numbers for the dashboard
* ``GET  /health``      liveness and corpus size
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import iterate_in_threadpool, run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app import agent, analytics, db, retrieval
from app.config import get_settings


class HistoryItem(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=8000)


class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    conversation_id: str | None = Field(default=None, pattern=r"^[0-9a-fA-F-]{36}$")
    history: list[HistoryItem] = Field(default_factory=list, max_length=20)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: retrieval.Mode | None = None


class FeedbackRequest(BaseModel):
    turn_id: int
    value: Literal[1, -1]


class RateLimiter:
    """Sliding-window limit per client address, kept in memory.

    Good enough for one process. With several API replicas each one counts on its
    own, so the real limit is ``limit x replicas``; a shared store (Redis) would
    fix that and is not built.
    """

    def __init__(self, limit: int, window_secs: float = 60.0):
        self.limit = limit
        self.window = window_secs
        self._calls: dict[str, deque[float]] = defaultdict(deque)

    def check(self, client: str, now: float | None = None) -> float:
        """Record one call. Returns 0 if allowed, else the seconds to wait."""
        now = time.monotonic() if now is None else now
        calls = self._calls[client]
        while calls and now - calls[0] >= self.window:
            calls.popleft()
        if len(calls) >= self.limit:
            return self.window - (now - calls[0])
        calls.append(now)
        return 0.0


def limited(limiter: RateLimiter):
    def dependency(request: Request) -> None:
        wait = limiter.check(request.client.host if request.client else "unknown")
        if wait > 0:
            raise HTTPException(
                429, f"Too many requests. Try again in {int(wait) + 1} seconds.", {"Retry-After": str(int(wait) + 1)}
            )

    return Depends(dependency)


def friendly_error(err: Exception) -> str:
    """A message that is safe to show: no key, no stack trace."""
    name = type(err).__name__
    if name == "RateLimitError":
        return "The answer model is at its rate limit. Wait a minute and ask again."
    if name == "GraphRecursionError":
        return "The agent needed too many steps for this question. Try a more specific question."
    return f"The agent failed ({name})."


@asynccontextmanager
async def lifespan(app: FastAPI):
    db.ensure_schema()
    yield
    db.close()


def create_app() -> FastAPI:
    settings = get_settings()
    app = FastAPI(title="Docs support agent", lifespan=lifespan)
    chat_limit = RateLimiter(settings.chat_rate_per_min)
    search_limit = RateLimiter(settings.search_rate_per_min)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins.split(","),
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        with db.pool().connection() as conn:
            row = conn.execute(
                "SELECT (SELECT count(*) FROM documents) AS pages, (SELECT count(*) FROM chunks) AS chunks"
            ).fetchone()
        return {"status": "ok", "llm_configured": settings.llm_configured, "llm_provider": settings.llm_provider, **row}

    @app.post("/search", dependencies=[limited(search_limit)])
    def search(req: SearchRequest):
        result = retrieval.search(req.query, top_k=req.top_k, mode=req.mode)
        return {"took_ms": result.took_ms, "hits": [hit.__dict__ for hit in result.hits]}

    @app.post("/chat", dependencies=[limited(chat_limit)])
    async def chat(req: ChatRequest):
        if not settings.llm_configured:
            raise HTTPException(503, "The answer model is not configured (no API key). /search still works.")

        def events():
            try:
                for event in agent.stream_answer(
                    req.question,
                    history=[item.model_dump() for item in req.history],
                    conversation_id=req.conversation_id,
                ):
                    yield f"data: {json.dumps(event, default=str)}\n\n"
            except Exception as err:  # the stream has started, so report the error inside it
                yield f"data: {json.dumps({'type': 'error', 'message': friendly_error(err)})}\n\n"

        return StreamingResponse(
            iterate_in_threadpool(events()), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.post("/feedback")
    async def feedback(req: FeedbackRequest):
        if not await run_in_threadpool(analytics.set_feedback, req.turn_id, req.value):
            raise HTTPException(404, "turn not found")
        return {"ok": True}

    @app.get("/analytics")
    def analytics_summary():
        analytics.rebuild_daily_metrics()
        return analytics.summary()

    return app


app = create_app()

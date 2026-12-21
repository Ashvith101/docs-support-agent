"""The agent graph, run with a scripted model: no API key, no network."""

from __future__ import annotations

from typing import Any

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from app import agent, db
from app.agent import NOT_FOUND, Source, cited_sources, code_grounding, normalise_citations, text_of


class ScriptedModel(BaseChatModel):
    """Returns the given messages in order. ``bind_tools`` is a no-op."""

    script: list[Any]
    position: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        message = self.script[self.position]
        self.position += 1
        if isinstance(message, Exception):
            raise message
        return ChatResult(generations=[ChatGeneration(message=message)])


def scripted(*messages: AIMessage | Exception) -> ScriptedModel:
    return ScriptedModel(script=list(messages))


def tool_call(name: str, **args) -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call-{name}"}])


def test_cited_sources_keeps_first_mention_order_and_ignores_unknown_numbers():
    sources = [Source(n, n * 10, "t", "h", "u", "s") for n in (1, 2, 3)]
    assert [s.number for s in cited_sources("Use X [2]. Then Y [1][2]. See [9].", sources)] == [2, 1]


@pytest.mark.db
def test_a_docs_question_searches_then_answers_with_citations(corpus):
    model = scripted(
        tool_call("search_docs", query="record conversation audio"),
        AIMessage(content="Add an audio buffer processor to the pipeline [1]."),
    )
    events = list(agent.stream_answer("How do I capture and save the conversation audio?", model=model))
    assert [e["type"] for e in events if e["type"] == "tool"] == ["tool"]
    done = events[-1]
    assert done["type"] == "done" and done["answered"] is True
    assert done["sources"][0]["url"].endswith("/guides/recording")
    with db.pool().connection() as conn:
        turn = conn.execute("SELECT * FROM turns WHERE id = %s", (done["turn_id"],)).fetchone()
        calls = conn.execute("SELECT tool, ok FROM tool_calls WHERE turn_id = %s", (done["turn_id"],)).fetchall()
        cites = conn.execute("SELECT count(*) AS n FROM citations WHERE turn_id = %s", (done["turn_id"],)).fetchone()
    assert turn["answered"] and turn["latency_ms"] is not None and turn["retrieval_ms"] is not None
    assert calls == [{"tool": "search_docs", "ok": True}] * 2  # the prefetch, then the model's own search
    assert cites["n"] == 1


@pytest.mark.db
def test_an_uncovered_question_is_logged_as_unanswered(corpus):
    model = scripted(
        tool_call("search_docs", query="kubernetes operator"),
        AIMessage(content=f"{NOT_FOUND} I searched for a Kubernetes operator."),
    )
    done = agent.answer("Is there a Kubernetes operator?", model=model)
    assert done["answered"] is False and done["sources"] == []
    with db.pool().connection() as conn:
        assert (
            conn.execute("SELECT answered FROM turns WHERE id = %s", (done["turn_id"],)).fetchone()["answered"] is False
        )


@pytest.mark.db
def test_the_analytics_tool_runs_safe_sql_and_reports_rejections_to_the_model(corpus):
    agent.answer("warm-up", model=scripted(AIMessage(content="hello")))
    model = scripted(
        tool_call("query_analytics", sql="DELETE FROM turns"),
        tool_call("query_analytics", sql="SELECT count(*) AS n FROM v_questions"),
        AIMessage(content="There has been 1 earlier question."),
    )
    done = agent.answer("How many questions so far?", model=model)
    assert "1 earlier question" in done["answer"]
    with db.pool().connection() as conn:
        calls = conn.execute(
            "SELECT ok FROM tool_calls WHERE turn_id = %s AND tool = 'query_analytics' ORDER BY id", (done["turn_id"],)
        ).fetchall()
        assert conn.execute("SELECT count(*) AS n FROM turns").fetchone()["n"] == 2  # nothing was deleted
    assert [c["ok"] for c in calls] == [False, True]


@pytest.mark.db
def test_a_model_that_never_stops_calling_tools_is_cut_off(corpus):
    from langgraph.errors import GraphRecursionError

    endless = scripted(*[tool_call("search_docs", query=f"q{i}") for i in range(50)])
    with pytest.raises(GraphRecursionError):
        agent.answer("loop", model=endless)


@pytest.mark.db
def test_a_tool_call_rejected_by_the_provider_is_retried(corpus):
    rejected = RuntimeError("Tool call validation failed: parameters for tool search_docs did not match schema")
    model = scripted(
        rejected,
        tool_call("search_docs", query="record audio"),
        AIMessage(content="Use an audio buffer processor [1]."),
    )
    assert agent.answer("How do I record?", model=model)["answered"] is True


@pytest.mark.db
def test_other_provider_errors_are_not_retried(corpus):
    with pytest.raises(RuntimeError, match="rate limit"):
        agent.answer("hi", model=scripted(RuntimeError("rate limit reached"), AIMessage(content="never")))


@pytest.mark.db
def test_a_failed_turn_is_logged_as_failed_and_kept_out_of_the_metrics(corpus):
    from app import analytics

    with pytest.raises(RuntimeError):
        agent.answer("hi", model=scripted(RuntimeError("rate limit reached")))
    agent.answer("hello", model=scripted(AIMessage(content="Hello.")))
    with db.pool().connection() as conn:
        rows = conn.execute("SELECT error FROM turns ORDER BY id").fetchall()
        visible = conn.execute("SELECT count(*) AS n FROM v_questions").fetchone()["n"]
    assert [r["error"] for r in rows] == ["RuntimeError", None]
    assert visible == 1
    analytics.rebuild_daily_metrics()
    assert analytics.summary()["totals"]["questions"] == 1


def test_model_specific_citation_marks_are_rewritten():
    assert (
        normalise_citations("Start it【8†L1-L4】. Then stop【9】. Keep [2].") == "Start it[8]. Then stop[9]. Keep [2]."
    )


@pytest.mark.db
def test_prefetched_results_let_the_model_answer_in_one_call(corpus):
    model = scripted(AIMessage(content="Add an audio buffer processor to the pipeline [1]."))
    done = agent.answer("How do I capture and save the conversation audio?", model=model)
    assert model.position == 1  # one model call, no tool call
    assert done["answered"] and done["sources"][0]["url"].endswith("/guides/recording")


def test_text_is_read_from_a_string_or_from_content_blocks():
    assert text_of("plain") == "plain"
    assert text_of([{"type": "text", "text": "a"}, {"type": "thinking", "signature": "x"}, "b"]) == "ab"


def test_code_lines_that_are_not_in_the_sources_are_reported():
    sources = [
        "Use it like this:\n```python\nbuffer = AudioBufferProcessor(num_channels=1)\nawait buffer.start_recording()\n```"
    ]
    answer = "Do this:\n```python\n# set up\nbuffer   =  AudioBufferProcessor(num_channels=1)\npipeline.add_processor(buffer)\n```"
    result = code_grounding(answer, sources)
    assert result == {"code_lines": 2, "ungrounded": ["pipeline.add_processor(buffer)"]}
    assert code_grounding("No code here.", sources) == {"code_lines": 0, "ungrounded": []}

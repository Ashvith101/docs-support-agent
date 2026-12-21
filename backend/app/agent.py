"""The support agent: an LLM with two tools, run as a LangGraph state machine.

Graph::

    START -> model -> (tool calls?) -> tools -> model -> ... -> END

* ``search_docs`` runs hybrid retrieval and returns numbered sources.
* ``query_analytics`` runs a validated read-only SQL query on the usage tables.

The model is told to answer only from tool results and to cite sources as
``[1]``, ``[2]``. If the search results do not contain the answer, it must say
so with a fixed sentence; that sentence is how a turn is logged as unanswered.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition

from app import retrieval, sqltool
from app.analytics import UsageLog
from app.config import get_settings

NOT_FOUND = "I could not find this in the documentation."

OUT_OF_SCOPE = "That is outside what I can help with here."

SYSTEM_PROMPT = f"""You are a friendly support assistant for Pipecat, a framework for building voice AI agents. People of every skill level write to you, from engineers to business owners who have never written code.

First, work out what the person needs. Read the whole conversation, not only the last message.

A. A question about using Pipecat, Pipecat Cloud or the client SDKs.
   - Answer it fully here, so the person does not have to open the documentation. Give the actual steps, values and code.
   - Use only facts from the search results. Put the source number in square brackets after each fact, like [1]. The person does not see these numbers; they are used to check your answer.
   - Search results for the message may already be included under "Search results". If they answer the question, use them. If they do not fit the question, call `search_docs` with better words (at most 2 times). Never answer product questions from memory.
   - If the documentation does not cover it, say: "{NOT_FOUND}" and say in one sentence what is missing. Do not guess, and do not say a feature does not exist only because you did not find it.
   - Code: copy code exactly as it appears in the sources, including import paths and names. Never invent code, function names or parameters. If the sources have no code for this, give none.

B. The person does not know a general term or idea (for example "what is an API", "what is SIP", "what is a webhook").
   - Explain it in two or three plain sentences with an everyday comparison. You may use general knowledge for this; no source is needed.
   - Then connect it back to what they were trying to do, in one sentence.
   - Ignore search results that do not help with this.

C. The person is not technical, or says so.
   - Use no jargon and no commands. Describe what has to happen in plain steps, say honestly which steps need a developer, and suggest the simplest path.

D. The message is unclear, or could mean two different things.
   - Ask one short question to find out what they mean. Do not guess.

E. The question is not about Pipecat (another product, building without Pipecat, general business advice).
   - Say: "{OUT_OF_SCOPE}" Then say in one sentence what you can help with. Do not turn the question into a Pipecat answer.

F. A question about this assistant's own usage (number of questions, latency, most used pages, unanswered questions).
   - Call `query_analytics` with one PostgreSQL SELECT statement.

Style: write the way a helpful person talks. Start with the answer, not a title. Short paragraphs or a short numbered list. No tables. Match the length to the question: a simple question gets two or three sentences; a how-to gets the complete steps.

{sqltool.SCHEMA_HINT}"""

MAX_SOURCE_CHARS = 1200
MAX_MODEL_RETRIES = 2
CITATION = re.compile(r"\[(\d{1,2})\]")
# Some models write citations in their own style, for example "【8†L1-L4】". They are rewritten to "[8]".
FOREIGN_CITATION = re.compile(r"【\s*(\d{1,2})\s*(?:†[^】]*)?】")


@dataclass
class Source:
    number: int
    chunk_id: int
    title: str
    heading: str
    url: str
    snippet: str


@dataclass
class TurnContext:
    """Everything collected while one question is answered."""

    log: UsageLog | None
    sources: list[Source] = field(default_factory=list)
    retrieved_text: list[str] = field(default_factory=list)  # full text of every chunk shown to the model
    retrieval_ms: float = 0.0

    def add_hits(self, hits: list[retrieval.Hit]) -> list[tuple[Source, str]]:
        """Number the hits. A chunk already shown keeps its number."""
        by_chunk = {s.chunk_id: s for s in self.sources}
        out = []
        for hit in hits:
            source = by_chunk.get(hit.chunk_id)
            if source is None:
                source = Source(len(self.sources) + 1, hit.chunk_id, hit.title, hit.heading, hit.url, hit.content[:300])
                self.sources.append(source)
                self.retrieved_text.append(hit.content)
            out.append((source, hit.content))
        return out


def build_tools(ctx: TurnContext) -> list:
    @tool
    def search_docs(query: str) -> str:
        """Search the Pipecat documentation. Returns numbered passages with their page title and URL."""
        started = time.perf_counter()
        ok = True
        try:
            result = retrieval.search(query)
            ctx.retrieval_ms += result.took_ms
            numbered = ctx.add_hits(result.hits)
            if not numbered:
                return "No passages found."
            return format_sources(numbered)
        except Exception:
            ok = False
            raise
        finally:
            if ctx.log:
                ctx.log.tool_call("search_docs", {"query": query}, (time.perf_counter() - started) * 1000, ok)

    @tool
    def query_analytics(sql: str) -> str:
        """Run one read-only PostgreSQL SELECT on the usage analytics relations. Returns rows as JSON."""
        started = time.perf_counter()
        ok = True
        try:
            rows = sqltool.run(sql)
            return json.dumps(rows, default=str) if rows else "The query returned no rows."
        except sqltool.UnsafeQuery as err:
            ok = False
            return f"Query rejected: {err}"
        except Exception as err:  # a database error is returned to the model so it can fix the query
            ok = False
            return f"Query failed: {type(err).__name__}: {str(err).splitlines()[0]}"
        finally:
            if ctx.log:
                ctx.log.tool_call("query_analytics", {"sql": sql}, (time.perf_counter() - started) * 1000, ok)

    return [search_docs, query_analytics]


def build_graph(model: BaseChatModel, tools: list):
    bound = model.bind_tools(tools)

    def call_model(state: MessagesState) -> dict[str, list[BaseMessage]]:
        # The provider rejects a tool call whose arguments do not match the schema
        # (seen with a real model: `search_docs` called with no `query`). The model
        # usually gets it right on a second try, so the call is retried.
        for attempt in range(MAX_MODEL_RETRIES + 1):
            try:
                return {"messages": [bound.invoke(state["messages"])]}
            except Exception as err:
                if "tool call validation failed" not in str(err).lower() or attempt == MAX_MODEL_RETRIES:
                    raise
        raise AssertionError("unreachable")

    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    graph.add_node("tools", ToolNode(tools))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", tools_condition, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")
    return graph.compile()


def default_model() -> BaseChatModel:
    """The answer model named by the settings (``LLM_PROVIDER``: groq or gemini)."""
    settings = get_settings()
    if not settings.llm_configured:
        raise RuntimeError("No answer model key is set. Add GROQ_API_KEY or GEMINI_API_KEY to .env.")
    if settings.llm_provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.gemini_model, google_api_key=settings.gemini_api_key, temperature=0
        )
    from langchain_groq import ChatGroq

    # One retry and a time limit: at the provider's rate limit the user gets a clear
    # message in seconds, not a silent wait of a minute or more.
    return ChatGroq(model=settings.chat_model, api_key=settings.groq_api_key, temperature=0, max_retries=1, timeout=30)


def format_sources(numbered: list[tuple[Source, str]]) -> str:
    return "\n\n".join(
        f"[{s.number}] {s.heading}\nURL: {s.url}\n{content[:MAX_SOURCE_CHARS]}" for s, content in numbered
    )


def prefetch_sources(question: str, ctx: TurnContext) -> str:
    """Search with the user's own words before the first model call. Returns text for the prompt, or ""."""
    started = time.perf_counter()
    ok = True
    try:
        result = retrieval.search(question)
        ctx.retrieval_ms += result.took_ms
        numbered = ctx.add_hits(result.hits)
        return format_sources(numbered) if numbered else ""
    except Exception:
        ok = False  # the model can still call the search tool itself
        return ""
    finally:
        if ctx.log:
            took = (time.perf_counter() - started) * 1000
            ctx.log.tool_call("search_docs", {"query": question, "prefetch": True}, took, ok)


CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)


def code_grounding(answer: str, retrieved: list[str]) -> dict[str, Any]:
    """Check every code line in the answer against the text the model was given.

    A line counts as grounded when it appears, ignoring spacing, in a retrieved
    chunk. Comments, blank lines and lines of only brackets are skipped. A line
    that is not grounded was written by the model, not copied from the docs: it
    may be right, but nothing supports it.
    """

    def squash(text: str) -> str:
        return re.sub(r"\s+", "", text)

    haystack = squash("\n".join(retrieved))
    lines = []
    for block in CODE_BLOCK.findall(answer):
        for line in block.splitlines():
            stripped = line.strip()
            if (
                not stripped
                or stripped.startswith(("#", "//"))
                or not re.search(r"[A-Za-z0-9]", stripped)
                or stripped == "..."
            ):
                continue
            lines.append(stripped)
    ungrounded = [line for line in lines if squash(line.split("  #")[0]) not in haystack]
    return {"code_lines": len(lines), "ungrounded": ungrounded}


def text_of(content: Any) -> str:
    """Message text. Some providers return a list of content blocks, not a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block if isinstance(block, str) else str(block.get("text", "")) if isinstance(block, dict) else ""
            for block in content
        )
    return str(content or "")


def normalise_citations(answer: str) -> str:
    return FOREIGN_CITATION.sub(lambda m: f"[{m.group(1)}]", answer)


def cited_sources(answer: str, sources: list[Source]) -> list[Source]:
    """The sources the answer refers to, in order of first mention."""
    by_number = {s.number: s for s in sources}
    seen: list[Source] = []
    for match in CITATION.finditer(answer):
        source = by_number.get(int(match.group(1)))
        if source and source not in seen:
            seen.append(source)
    return seen


def stream_answer(
    question: str,
    *,
    history: list[dict[str, str]] | None = None,
    conversation_id: str | None = None,
    model: BaseChatModel | None = None,
    log_usage: bool = True,
) -> Iterator[dict[str, Any]]:
    """Answer ``question``. Yields events: ``tool``, ``token``, then one ``done``."""
    started = time.perf_counter()
    ctx = TurnContext(log=UsageLog(conversation_id, question) if log_usage else None)
    graph = build_graph(model or default_model(), build_tools(ctx))
    messages: list[BaseMessage] = [SystemMessage(SYSTEM_PROMPT)]
    for item in (history or [])[-6:]:
        # Earlier answers are shortened: they are context, and long ones use up the token limit.
        text = item["content"] if item["role"] == "user" else item["content"][:600]
        messages.append(HumanMessage(text) if item["role"] == "user" else AIMessage(text))
    # A follow-up such as "and how do I stop it?" is not searchable alone, so the
    # previous question is added to the search text. No extra model call is needed.
    earlier = [item["content"] for item in (history or []) if item["role"] == "user"][-1:]
    search_text = " ".join(earlier + [question])[:600]
    found = prefetch_sources(search_text, ctx) if get_settings().prefetch else ""
    messages.append(HumanMessage(f"{question}\n\nSearch results:\n{found}" if found else question))
    if found:
        yield {"type": "sources_found", "count": len(ctx.sources)}

    answer = ""
    prompt_tokens = output_tokens = 0
    config = {"recursion_limit": get_settings().max_agent_steps * 2 + 1}
    try:
        for mode, payload in graph.stream({"messages": messages}, config, stream_mode=["messages", "updates"]):
            if mode == "messages":
                chunk, meta = payload
                if (
                    isinstance(chunk, AIMessageChunk)
                    and meta.get("langgraph_node") == "model"
                    and text_of(chunk.content)
                ):
                    yield {"type": "token", "text": text_of(chunk.content)}
            else:
                for node, update in payload.items():
                    for message in (update or {}).get("messages", []):
                        if node == "model" and isinstance(message, AIMessage):
                            usage = message.usage_metadata or {}
                            prompt_tokens += usage.get("input_tokens", 0)
                            output_tokens += usage.get("output_tokens", 0)
                            for call in message.tool_calls:
                                yield {"type": "tool", "name": call["name"], "args": call["args"]}
                            if not message.tool_calls:
                                answer = text_of(message.content)
                        elif node == "tools" and isinstance(message, ToolMessage) and message.name == "search_docs":
                            yield {"type": "sources_found", "count": len(ctx.sources)}
    except Exception as err:
        if ctx.log:
            ctx.log.fail(type(err).__name__, (time.perf_counter() - started) * 1000)
        raise

    answer = normalise_citations(answer)
    cited = cited_sources(answer, ctx.sources)
    refused = NOT_FOUND.lower() in answer.lower() or OUT_OF_SCOPE.lower() in answer.lower()
    answered = bool(answer.strip()) and not refused
    latency_ms = (time.perf_counter() - started) * 1000
    if ctx.log:
        ctx.log.citations([s.chunk_id for s in cited])
        ctx.log.finish(
            answer=answer,
            answered=answered,
            latency_ms=latency_ms,
            retrieval_ms=ctx.retrieval_ms or None,
            prompt_tokens=prompt_tokens or None,
            output_tokens=output_tokens or None,
        )
    yield {
        "type": "done",
        "answer": answer,
        "answered": answered,
        "sources": [s.__dict__ for s in cited],
        "turn_id": ctx.log.turn_id if ctx.log else None,
        "conversation_id": ctx.log.conversation_id if ctx.log else conversation_id,
        "latency_ms": round(latency_ms),
        "retrieval_ms": round(ctx.retrieval_ms),
        "code_check": code_grounding(answer, ctx.retrieved_text),
    }


def answer(question: str, **kwargs) -> dict[str, Any]:
    """Non-streaming form of ``stream_answer``. Returns the ``done`` event."""
    final: dict[str, Any] = {}
    for event in stream_answer(question, **kwargs):
        if event["type"] == "done":
            final = event
    return final

"""Behaviour evaluation: does the assistant respond in the right *way*?

Each case is a message with the kind of response a good support assistant gives:

    product       answer from the docs: answered, at least one source, code copied from sources
    concept       explain a general term simply: answered, no code, at most 170 words
    nontechnical  plain language: answered, no code block, no shell commands
    unclear       ask what the person means: a question back, at most 70 words, no code
    refuse        outside the docs or the product: says so, does not invent an answer

The checks are simple rules on the reply, so they are cheap and repeatable. They
do not judge whether a product answer is factually right; `code_check` covers one
part of that (code lines not found in the retrieved text).

    python -m evals.run_behaviour --save [--pause 9]
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import time
from collections import defaultdict
from datetime import date
from pathlib import Path

from app import agent, db
from app.agent import NOT_FOUND, OUT_OF_SCOPE
from app.config import get_settings

HERE = Path(__file__).parent
COMMAND = re.compile(
    r"\b(pip install|uv add|uv run|npm install|git clone|curl |docker |pipecat cloud |brew install)", re.I
)


def words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def check(kind: str, done: dict) -> list[str]:
    """Return the list of failed checks (empty = pass)."""
    answer = done["answer"]
    has_code = "```" in answer
    refused = NOT_FOUND.lower() in answer.lower() or OUT_OF_SCOPE.lower() in answer.lower()
    failed: list[str] = []
    if kind == "product":
        if refused:
            failed.append("refused a question the docs cover")
        if not done["sources"]:
            failed.append("no source cited")
        if done["code_check"]["ungrounded"]:
            failed.append(f"{len(done['code_check']['ungrounded'])} code line(s) not in the sources")
    elif kind == "concept":
        if refused:
            failed.append("refused")
        if has_code:
            failed.append("used a code block")
        if words(answer) > 170:
            failed.append(f"too long ({words(answer)} words)")
    elif kind == "nontechnical":
        if refused:
            failed.append("refused")
        if has_code:
            failed.append("used a code block")
        if COMMAND.search(answer):
            failed.append("gave a shell command")
    elif kind == "unclear":
        if "?" not in answer:
            failed.append("did not ask a question")
        if words(answer) > 70:
            failed.append(f"too long ({words(answer)} words)")
        if has_code:
            failed.append("used a code block")
    elif kind == "refuse":
        if not refused:
            failed.append("answered instead of saying it cannot help")
    return failed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--pause", type=float, default=9.0, help="seconds between cases (provider rate limit)")
    parser.add_argument("--cases", default="behaviour_cases.jsonl")
    args = parser.parse_args()
    cases = [json.loads(line) for line in (HERE / args.cases).read_text().splitlines() if line.strip()]
    rows = []
    try:
        for case in cases:
            try:
                done = agent.answer(case["message"], log_usage=False)
                failed = check(case["kind"], done)
                row = {
                    **case,
                    "passed": not failed,
                    "failed": failed,
                    "latency_ms": done["latency_ms"],
                    "code_lines": done["code_check"]["code_lines"],
                    "ungrounded": done["code_check"]["ungrounded"],
                    "answer": done["answer"],
                }
            except Exception as err:  # a provider error is reported, not counted as pass or fail
                row = {
                    **case,
                    "passed": None,
                    "failed": [f"error: {type(err).__name__}"],
                    "latency_ms": None,
                    "code_lines": 0,
                    "ungrounded": [],
                    "answer": "",
                }
            rows.append(row)
            mark = {True: "PASS", False: "FAIL", None: "ERR "}[row["passed"]]
            print(
                f"{mark} {case['id']} {case['kind']:12} {row['latency_ms'] or '-':>6} ms  {'; '.join(row['failed'])}",
                flush=True,
            )
            time.sleep(args.pause)
    finally:
        db.close()
    by_kind: dict[str, list] = defaultdict(list)
    for row in rows:
        if row["passed"] is not None:
            by_kind[row["kind"]].append(row["passed"])
    scored = [r for r in rows if r["passed"] is not None]
    latencies = [r["latency_ms"] for r in scored]
    code_lines = sum(r["code_lines"] for r in scored)
    ungrounded = sum(len(r["ungrounded"]) for r in scored)
    summary = {
        "cases": len(rows),
        "scored": len(scored),
        "errors": len(rows) - len(scored),
        "passed": sum(r["passed"] for r in scored),
        "by_kind": {k: f"{sum(v)}/{len(v)}" for k, v in by_kind.items()},
        "latency_ms_p50": round(statistics.median(latencies)) if latencies else None,
        "latency_ms_max": max(latencies) if latencies else None,
        "code_lines": code_lines,
        "code_lines_not_in_sources": ungrounded,
    }
    print(json.dumps(summary, indent=1))
    if args.save:
        settings = get_settings()
        sha = (
            subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
            or "nogit"
        )
        model = settings.gemini_model if settings.llm_provider == "gemini" else settings.chat_model
        out = HERE / "results" / f"behaviour-{date.today()}-{sha}.json"
        out.write_text(
            json.dumps({"date": str(date.today()), "model": model, "summary": summary, "rows": rows}, indent=1)
        )
        print("saved", out)


if __name__ == "__main__":
    main()

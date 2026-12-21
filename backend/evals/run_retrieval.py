"""Retrieval evaluation: does the right documentation page come back?

For each question the gold answer is a set of page paths. A question is a hit at
rank k when one of the first k returned chunks is from a gold page. Runs the
three retrieval modes on the same questions so they can be compared.

    python -m evals.run_retrieval            # print a table
    python -m evals.run_retrieval --save     # also write evals/results/<date>-<sha>.json
    python -m evals.run_retrieval --min-hit5 0.9   # exit 1 below the gate (used in CI)
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path

from app import db
from app.retrieval import search

HERE = Path(__file__).parent
MODES = ("vector", "keyword", "hybrid", "pages")
K = 5


def first_gold_rank(paths: list[str], gold: list[str]) -> int | None:
    for rank, path in enumerate(paths, start=1):
        if any(path.startswith(prefix) for prefix in gold):
            return rank
    return None


def percentile(values: list[float], pct: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(pct / 100 * (len(ordered) - 1)))]


def evaluate(questions: list[dict], mode: str) -> dict:
    ranks: list[int | None] = []
    latencies: list[float] = []
    misses: list[dict] = []
    for q in questions:
        result = search(q["question"], top_k=K, mode=mode)
        rank = first_gold_rank([h.path for h in result.hits], q["gold_paths"])
        ranks.append(rank)
        latencies.append(result.took_ms)
        if rank is None:
            misses.append({"id": q["id"], "question": q["question"], "got": [h.path for h in result.hits[:3]]})
    n = len(questions)
    return {
        "mode": mode,
        "questions": n,
        "hit@1": round(sum(r == 1 for r in ranks) / n, 3),
        "hit@3": round(sum(r is not None and r <= 3 for r in ranks) / n, 3),
        "hit@5": round(sum(r is not None for r in ranks) / n, 3),
        "mrr@5": round(sum(1 / r for r in ranks if r) / n, 3),
        "latency_ms_p50": round(statistics.median(latencies), 1),
        "latency_ms_p95": round(percentile(latencies, 95), 1),
        "misses": misses,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--min-hit5", type=float, help="fail if hit@5 of the default mode is below this value")
    args = parser.parse_args()
    questions = [
        json.loads(line) for line in (HERE / "retrieval_questions.jsonl").read_text().splitlines() if line.strip()
    ]
    try:
        search("warm up", mode="vector")  # load the embedding model before timing
        results = [evaluate(questions, mode) for mode in MODES]
        with db.pool().connection() as conn:
            corpus = conn.execute(
                "SELECT (SELECT count(*) FROM documents) AS pages, (SELECT count(*) FROM chunks) AS chunks"
            ).fetchone()
    finally:
        db.close()
    print(f"{'mode':8} {'hit@1':>6} {'hit@3':>6} {'hit@5':>6} {'mrr@5':>6} {'p50 ms':>7} {'p95 ms':>7}")
    for r in results:
        print(
            f"{r['mode']:8} {r['hit@1']:>6} {r['hit@3']:>6} {r['hit@5']:>6} {r['mrr@5']:>6} {r['latency_ms_p50']:>7} {r['latency_ms_p95']:>7}"
        )
    from app.config import get_settings

    default = next(r for r in results if r["mode"] == get_settings().retrieval_mode)
    for miss in default["misses"]:
        print("MISS", miss["id"], miss["question"], "->", miss["got"][:2])
    if args.save:
        sha = (
            subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
            or "nogit"
        )
        out = HERE / "results" / f"{date.today()}-{sha}.json"
        out.write_text(
            json.dumps({"date": str(date.today()), "git": sha, "corpus": corpus, "results": results}, indent=1)
        )
        print("saved", out)
    if args.min_hit5 is not None and default["hit@5"] < args.min_hit5:
        print(f"FAIL: {default['mode']} hit@5 {default['hit@5']} < {args.min_hit5}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

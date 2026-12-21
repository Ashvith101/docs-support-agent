# Evaluation

`retrieval_questions.jsonl`: 60 questions. Each has `gold_paths`, the page paths (prefix match) that contain the answer. The questions were written from the list of page titles, before any retrieval run, in the words a user would use and not the words of the page.

`run_retrieval.py` runs the three retrieval modes and reports hit@1, hit@3, hit@5, MRR@5 and latency. `--min-hit5 0.80` makes it exit with an error below the gate; CI uses this, so a change that lowers retrieval quality fails the build.

`results/baseline-2026-12-18.json` is the first full run, with the list of misses per mode.

## Experiments on 2026-12-18

| Change | hit@1 | hit@5 | Kept? |
|---|---|---|---|
| Vector only (baseline) | 0.583 | 0.833 | yes, default |
| + keyword list, RRF, equal weight | 0.483 | 0.700 | no |
| + keyword list, weight 0.1 to 0.5 | 0.50 to 0.55 | 0.75 to 0.83 | no |
| + cross-encoder rerank of top 15 (MiniLM-L-6) | 0.550 | 0.817 | no (also +480 ms) |
| + at most 1 or 2 chunks per page in the top 5 | 0.583 | 0.833 | no change |

The gold labels were not changed after the runs.

## Behaviour evaluation (2026-12-18)

`behaviour_cases.jsonl`: 30 messages in five kinds (product question, general term, non-technical person, unclear message, outside the docs or the product). They were written after the assistant's rules were changed, and none of them is a message that was used to write those rules. `run_behaviour.py` checks each reply with simple rules (see the file header) and checks every code line in a reply against the retrieved text.

First run, Groq `openai/gpt-oss-120b`, free tier:

| Kind | Passed |
|---|---|
| Outside the docs or the product (must say so) | 9 / 9 |
| Non-technical person (no code, no commands) | 3 / 3 |
| Unclear message (must ask back) | 3 / 4 |
| General term (short, simple, no code) | 4 / 5 |
| Product question (cited, all code from sources) | 2 / 6 |
| Not scored: provider rate-limit errors | 3 |

Overall 21 of 27 scored. Median reply time 3.0 s, slowest 16.5 s.

Code check: 63 code lines in the replies, 7 not found in the retrieved text (11%). Reading them: some are small adaptations of a docs example (a renamed function in a JSON sample), and some are written by the model with nothing behind them (file-writing code for transcripts). The import `from pipecat.frames.frames import OutputDTMFUrgentFrame` is a real case: the class is in the docs, but that import line was not in the text the model was given.

What this says: the conversation rules hold on new messages. Product answers are the weak part: the model still adds code of its own in about one answer in two. This is the main open problem.

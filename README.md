# Seashore Reads Book Club assistant + eval sandbox

A small Q&A assistant for a book club, and an eval runner that shows where it fails.
The whole knowledge base is injected into the prompt, so there is no retrieval step.
No personal data is included in the training. 

## Setup

```sh
uv sync
cp .env.example .env      # Windows: copy .env.example .env
```

Add your Anthropic API key to `.env`.

## Use

```sh
uv run app.py                                  # chat; /mode v1_baseline switches prompt
uv run app.py -q "Where do you meet?"          # one question

uv run evals/run_eval.py --mode v1_baseline    # run all 20 cases
uv run evals/run_eval.py --mode v2_hardened
uv run evals/compare.py                        # pass rates, regressions, fixes

uv run evals/run_eval.py --mode v2_hardened --ids venue_current book_count
uv run evals/run_eval.py --mode v2_hardened --no-judge

uv run -m unittest                             # test the graders, no API key needed
```

## Files

| Path | What it is |
|---|---|
| `data/bookclub_kb.md` | Club facts, the single source of truth |
| `prompts/*.md` | One system prompt per mode |
| `app.py` | Chat CLI, model call and logging |
| `evals/dataset.jsonl` | 20 labelled cases |
| `evals/checks.py` | Deterministic checks. The entry syntax is explained at the top |
| `evals/judge.py` | LLM judge rubric |
| `evals/results/` | One JSON file per run, plus `latest_report.md` (overwritten each run) |
| `logs/runs.jsonl` | Every interaction, chat and eval (not committed) |

## How a case is scored

A case passes only if both layers pass:

1. **Deterministic checks**: `must_include` and `must_not_include`.
2. **LLM judge**: pass, fail or n/a on faithfulness, abstention, policy nuance, and completeness and conciseness.

API failures and unusable judge replies count as errors. They are left out of the pass rate.

## Reading the results

- **Runs vary.** Current Claude models don't accept a temperature setting, so the same prompt can score differently twice. One case is worth 5 points. Rerun a flipped case with `--ids` before you treat it as a real regression.
- **The judge can be wrong.** Read its reasons in the report, and tighten `judge_criteria` when you disagree.
- **v2 was written with these failure categories in mind.** A high v2 score shows that it handles these cases, not that it handles new ones. Add questions from real members over time.

## The loop

Run an eval, read `latest_report.md`, change one thing in `prompts/v2_hardened.md`, rerun, then compare.
To compare two v2 runs, pass both files: `uv run evals/compare.py old.json new.json`.

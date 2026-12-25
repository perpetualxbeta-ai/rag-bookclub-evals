# Seashore Reads Book Club assistant + eval sandbox

A small Q&A assistant for a book club, and an eval runner that shows where it fails.
The whole knowledge base is injected into the prompt, so there is no retrieval step.
It uses only free models: the Gemini API free tier, or local models through [Ollama](https://ollama.com).
No personal data is included in the training. 

## Setup

```sh
uv sync
cp .env.example .env
```

Get a free key at <https://aistudio.google.com/apikey> and paste it after `GEMINI_API_KEY=` in `.env`.
A Gemini app plan does not include a key, but anyone with a Google account can create one.
Never commit `.env` or paste the key anywhere else.

### Choosing models

Set `ASSISTANT_MODEL` and `JUDGE_MODEL` in `.env`. Names starting with `gemini` go to Google. Any other name goes to Ollama.

| Setup | Good for |
|---|---|
| Gemini for both (default) | Speed. Nothing runs on your computer |
| Ollama assistant, Gemini judge | Finding more failures, with an independent judge |
| Ollama for both | Privacy, and no daily limit. Slow on 8 GB of memory |

### Gemini free tier

- **Limits:** a full run makes about 40 requests (20 answers, 20 verdicts). Flash-Lite models allow far more requests a day than Flash models. See yours at <https://aistudio.google.com/rate-limit>.
- **Pace:** requests are spaced to 9 a minute, so a full run takes about 5 minutes. Change it with `GEMINI_RPM`.
- **Privacy:** Google may use free-tier prompts and answers to improve its products, and people may review them. Do not type personal or confidential information into the chat.

## Use

```sh
uv run app.py                                  # chat; /mode v1_baseline switches prompt
uv run app.py -q "Where do you meet?"          # one question

uv run evals/run_eval.py --mode v1_baseline    # run all 20 cases
uv run evals/run_eval.py --mode v2_hardened
uv run evals/compare.py                        # pass rates, regressions, fixes

uv run evals/run_eval.py --mode v2_hardened --ids venue_current book_count
uv run evals/run_eval.py --mode v2_hardened --no-judge

uv run -m unittest                             # test the graders, no model needed
```

## Files

| Path | What it is |
|---|---|
| `data/bookclub_kb.md` | Club facts, the single source of truth |
| `prompts/*.md` | One system prompt per mode |
| `app.py` | Chat CLI and logging |
| `llm.py` | Gemini and Ollama calls, model names and settings |
| `evals/dataset.jsonl` | 20 labelled cases |
| `evals/checks.py` | Deterministic checks. The entry syntax is explained at the top |
| `evals/judge.py` | LLM judge rubric |
| `evals/results/` | One JSON file per run, plus `latest_report.md` (overwritten each run) |
| `OBSERVATIONS.md` | Findings from real runs, including the limits of free local models |
| `logs/runs.jsonl` | Every interaction, chat and eval (not committed) |

## How a case is scored

A case passes only if both layers pass:

1. **Deterministic checks**: `must_include` and `must_not_include`.
2. **LLM judge**: pass, fail or n/a on faithfulness, abstention, policy nuance, and completeness and conciseness.

Model failures and unusable judge replies count as errors. They are left out of the pass rate.

## Reading the results

- **Small judges make mistakes.** This is the weakest part of a fully local setup, and a larger judge can still be wrong. Read the judge's reasons in the report before you trust a score. When it disagrees with the deterministic checks, check by hand.
- **Use a different, stronger model as judge** when you can. A model grading its own answers tends to be lenient.
- **Keep the models fixed when comparing prompts.** `compare.py` warns you if they differ between runs.
- **Reruns are mostly repeatable.** Temperature is 0 and the seed is fixed, but results can still shift after a model update. One case is worth 5 points.
- **v2 was written with these failure categories in mind.** A high v2 score shows that it handles these cases, not that it handles new ones. Add questions from real members over time.

## The loop

Run an eval, read `latest_report.md`, change one thing in `prompts/v2_hardened.md`, rerun, then compare.
To compare two v2 runs, pass both files: `uv run evals/compare.py old.json new.json`.

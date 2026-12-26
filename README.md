# Seashore Reads Book Club assistant + eval sandbox

A Q&A assistant for a Singapore book club, with an eval suite that shows where it fails.
It compares prompts and models on three things:

- **Quality:** code checks and an LLM judge
- **Latency:** time to first token and total time
- **Cost:** tokens x list price, next to what you were really charged

It runs on the Gemini API free tier, [OpenRouter](https://openrouter.ai), or local models through [Ollama](https://ollama.com).
The whole knowledge base is injected into the prompt, so there is no retrieval step.
No personal data is included in the training. 

## Setup

```sh
uv sync
cp .env.example .env
```

Get a free key at <https://aistudio.google.com/apikey> and paste it after `GEMINI_API_KEY=` in `.env`.
A Gemini app plan does not include a key, but anyone with a Google account can create one.
Never commit `.env` or paste the key anywhere else.

Check that it works with one question:

```sh
uv run app.py -q "Where do you meet?"
```

### Choosing models

Set `ASSISTANT_MODEL` and `JUDGE_MODEL` in `.env`. The name decides where a request goes:

| Name | Goes to |
|---|---|
| `gemini-...` | Google |
| `openrouter/<vendor>/<model>` | OpenRouter. Copy the model ID from its site and put `openrouter/` in front |
| anything else | Ollama. Run `ollama list` to see the models you have |

Common setups:

| Setup | Good for |
|---|---|
| Gemini for both (default) | Speed. Nothing runs on your computer |
| Ollama assistant, Gemini judge | Finding more failures, with an independent judge |
| OpenRouter assistant, Gemini judge | Comparing many models with one judge |
| Ollama for both | Privacy, and no daily limit. Slow on 8 GB of memory |

### Gemini free tier

- **Limits:** a full run makes about 60 requests (30 answers, 30 verdicts). Flash-Lite models allow far more requests a day than Flash models. See yours at <https://aistudio.google.com/rate-limit>.
- **Pace:** requests are spaced to 9 a minute, so a full run takes about 7 minutes. Change it with `GEMINI_RPM`.
- **Privacy:** Google may use free-tier prompts and answers to improve its products, and people may review them. Do not type personal or confidential information into the chat.

### OpenRouter

- **Key:** create one at <https://openrouter.ai/keys> and paste it after `OPENROUTER_API_KEY=` in `.env`. If you get an unexplained `400`, the key may have been pasted twice: see `OBSERVATIONS.md`.
- **Cost:** models ending in `:free` are not charged. Any other model spends your credits.
- **Limits:** free models allow 20 requests a minute, and 50 a day until you have bought 10 credits, then 1,000. A full run makes 30 requests, so 50 a day is enough for one. Use a judge from another provider, or it needs 60.
- **Judge:** pick a model that supports structured outputs, or the request is refused.
- **Avoid `openrouter/free` in evals.** It picks a random model for each question, so the scores describe no model in particular.
- **Privacy:** some free models keep prompts and answers for training.

## Use

**Chat, or ask one question.** In the chat, `/mode v1_baseline` switches prompt.

```sh
uv run app.py
uv run app.py -q "Where do you meet?"
```

**Compare the two prompts.** Each eval runs all 30 cases. `compare.py` shows pass rates, latency, cost, regressions and fixes.

```sh
uv run evals/run_eval.py --mode v1_baseline
uv run evals/run_eval.py --mode v2_hardened
uv run evals/compare.py
```

**Compare models.** List as many as you like after `--models`. They all get the same judge. `leaderboard.py` ranks every model you have run.

```sh
uv run evals/run_eval.py --mode v2_hardened --models gemini-3.5-flash-lite openrouter/nvidia/nemotron-3.5-lightning:free llama3.2:3b
uv run evals/leaderboard.py
```

**Run less.** Pick cases by id, or skip the judge. `compare.py` and `leaderboard.py` ignore these partial runs.

```sh
uv run evals/run_eval.py --mode v2_hardened --ids venue_current book_count
uv run evals/run_eval.py --mode v2_hardened --no-judge
```

**Test the graders.** The first command checks that the judge still catches known mistakes. The second needs no model.

```sh
uv run evals/check_judge.py
uv run -m unittest
```

## Files

| Path | What it is |
|---|---|
| `data/bookclub_kb.md` | Club facts, the single source of truth |
| `prompts/*.md` | One system prompt per mode |
| `app.py` | Chat CLI and logging |
| `llm.py` | Gemini, OpenRouter and Ollama calls, timing, model names and settings |
| `prices.json`, `pricing.py` | Token prices, and tokens x price |
| `evals/dataset.jsonl` | 30 labelled cases. The last 10 are harder: false premises, dates to work out, general knowledge, split answers |
| `evals/checks.py` | Deterministic checks. The entry syntax is explained at the top |
| `evals/judge.py` | LLM judge rubric |
| `evals/check_judge.py` | Tests the judge itself on answers with a known verdict |
| `evals/metrics.py` | Quality, latency and cost of a run |
| `evals/leaderboard.py` | Ranks models across runs |
| `evals/results/` | One JSON file per run, plus `latest_report.md` (overwritten each run) |
| `OBSERVATIONS.md` | Findings from real runs, including the limits of free local models |
| `logs/runs.jsonl` | Every interaction, chat and eval (not committed) |

## How a case is scored

A case passes only if both layers pass:

1. **Deterministic checks**: `must_include` and `must_not_include`.
2. **LLM judge**: pass, fail or n/a on faithfulness, abstention, policy nuance, and completeness and conciseness.

Model failures and unusable judge replies count as errors. They are left out of the pass rate.

## What is measured

| | Measure | Meaning |
|---|---|---|
| Quality | Pass rate | Cases that pass both layers |
| | Accuracy | Cases that pass the code checks. `next_book` has none, so this is out of 29 |
| | Rubric | Judge criteria passed, out of those that applied. Also shown per criterion |
| Latency | Time to first token | Until the first visible text. Hidden reasoning counts as waiting |
| | Total time | Until the end of the reply |
| Cost | List price | Tokens x price. Reasoning tokens count as output |
| | Charged | What you really pay: $0 for Ollama and the Gemini free tier, and OpenRouter's own figure |

- **Latency leaves out** model loading, retries and rate-limit waits. The report shows loading and retries separately.
- **With 30 cases, p95 is the second slowest answer.** Treat it as a hint.
- **The list price shows what a free model would cost** once you outgrow the free tier. A `:free` OpenRouter model uses the price of its paid version, if there is one. Ollama counts as $0, which leaves out electricity.
- **An unknown price shows as `unknown`, never as $0.** Add the model to `prices.json`. OpenRouter prices are fetched live. Gemini prices were checked on 2026-12-26, so check them now and then.
- **Judging is listed on its own line**, because members would never cause that cost.
- **Cache discounts are ignored**, so the list price is an upper limit.

## Example results

Live runs of `v2_hardened` on 2026-12-26, judged by `gemini-3.5-flash-lite`:

| Model | Pass rate | First token, median | Total time, median | List price per 1,000 answers |
|---|---|---|---|---|
| `gemini-3.5-flash-lite` | 20/20 | 849 ms | 1.1 s | $0.37 |
| `openrouter/nvidia/nemotron-3.5-lightning:free` | 20/20 | 7.4 s | 8.2 s | $0.10 |

These used the first 20 cases and an earlier, more lenient rubric, so do not compare them with new runs.
Both models got full marks, which is why 10 harder cases were added and the judge was made stricter.

## Reading the results

- **Small judges make mistakes.** This is the weakest part of a fully local setup, and a larger judge can still be wrong. Read the judge's reasons in the report before you trust a score. When it disagrees with the deterministic checks, check by hand.
- **Use a different, stronger model as judge** when you can. A model grading its own answers tends to be lenient.
- **Compare latency only on the same computer and network.** Ollama speed depends on your hardware, and hosted speed on the time of day.
- **Keep the models fixed when comparing prompts.** `compare.py` warns you if they differ between runs.
- **Rerun everything after you change the rubric.** Nothing warns you about this: old and new scores will look comparable, but they are not.
- **Reruns are mostly repeatable.** Temperature is 0 and the seed is fixed, but results can still shift after a model update. One case is worth about 3 points.
- **v2 was written with these failure categories in mind.** A high v2 score shows that it handles these cases, not that it handles new ones. Add questions from real members over time.

## The loop

Run an eval, read `latest_report.md`, change one thing in `prompts/v2_hardened.md`, rerun, then compare.
To compare two v2 runs, pass both files: `uv run evals/compare.py old.json new.json`.

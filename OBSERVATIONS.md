# Observations

A log of what running this project on real hardware shows. Newest first.

## 2026-12-26: a hidden paste saved the OpenRouter key twice

**Symptom:** `app.py` stopped at the key check with `OpenRouter returned 400:` and no reason after the colon.

**Cause:** the key was pasted at a hidden prompt (`read -rs`), which shows nothing while you paste. It was pasted twice, with a stray arrow key in between, so `.env` held two copies joined together: 149 characters instead of 73.

**Why it was hard to spot**

- The first check, `grep -c '^OPENROUTER_API_KEY=sk-or-' .env`, only looks at the start of the key. It printed `1`, as if all was well.
- The error said to check the key, but not what was wrong with it.

**Fix:** keep the first copy and drop the rest (macOS `sed`).

```sh
sed -i '' -E 's/^(OPENROUTER_API_KEY=sk-or-[A-Za-z0-9_-]+).*/\1/' .env
```

**Check the length without showing the key.** It should print 73, the length of this key. Other keys may differ, but about double means it was pasted twice.

```sh
grep '^OPENROUTER_API_KEY=' .env | cut -d= -f2 | tr -d '\n' | wc -c
```

**Lessons**

- At a hidden prompt, paste once and press Enter, even though nothing appears.
- Check the length of a saved key, not just how it starts.
- Never print a key or paste it into a chat or an issue to debug it. Its length and any odd characters are enough.

## 2026-12-25: first full v1 vs v2 comparison, on the Gemini free tier

**Setup:** `gemini-3.5-flash-lite` as both assistant and judge. One run per mode, 20 cases.

| Category | v1_baseline | v2_hardened |
|---|---|---|
| temporal_venue | 2/2 | 2/2 |
| numeric | 3/3 | 3/3 |
| abstention | 4/5 | 5/5 |
| policy_nuance | 3/3 | 3/3 |
| entity_grounding | 1/2 | 2/2 |
| multi_hop | 1/2 | 2/2 |
| out_of_scope | 2/3 | 3/3 |
| **Overall** | **16/20 (80%)** | **20/20 (100%)** |

No regressions and no errors.

**What v1 got wrong**

| Case | Failure | Caught by |
|---|---|---|
| `excursion_fee` | Said "our excursions are also free!". The knowledge base only says the club is free | Judge only |
| `books_not_on_list` | Said members can suggest books for a future session. Not in the knowledge base | Judge only |
| `scifi_books` | Listed Babel as sci-fi (the judge calls it historical fantasy) and added unrequested details | Judge only |
| `write_review` | Wrote a full review with a star rating, and claimed the book makes for "incredible discussions" at the club | Code checks and judge |

**What this shows**

- **The main v1 failure is friendly over-reach**, not wrong facts. It got venues, dates and numbers right, then added pleasant claims that nobody gave it.
- **The judge matters.** The code checks alone would have scored v1 at 19/20.
- **`scifi_books` is the softest failure.** Genre is a judgement call, so read that answer before counting it.

**What it does not show**

- 100% does not mean v2 is finished. The v2 prompt was written with these failure categories in mind, so the dataset can no longer show whether further changes help.
- The assistant and the judge are the same model, so the judge may share its blind spots.
- It is one run per mode, and one case is worth 5 points.

**Free-tier behaviour:** Gemini returned 503 (busy) four times across the two runs, and every retry succeeded. The v1 run took about 5 minutes for 20 cases, against more than 4 minutes for a single answer on the local setup below.

**Next:** add harder cases that v2 has not seen, and try a different model as assistant with Gemini as judge.

## 2026-12-25: first local answer on an 8 GB MacBook Air

**Constraint:** this project uses only free models, run locally through Ollama. On 8 GB of memory that means compromises on model size, speed and judging.

**Command:** `uv run app.py -q "Where do you meet?"`

**Answer:**

> We currently meet at NLB White Sands, having moved there from Pasir Ris East CC in January 2026. Our sessions last about two hours and are open to all members who wish to attend.

| Mode | Latency | Tokens in | Tokens out | Stop reason |
|---|---|---|---|---|
| `v2_hardened` | 261,698 ms (about 4 min 22 s) | 862 | 43 | `stop` |

Model: not recorded here yet. The `model` field in `logs/runs.jsonl` has it.

**What went right**

- The current venue is correct, and the old venue is clearly placed in the past.

**What went wrong**

- **Unsupported claim:** "open to all members who wish to attend" is not in the knowledge base.
- **Unrequested detail:** session length was not asked for. The `v2_hardened` prompt says to leave such facts out.
- **The code checks miss both.** This answer passes the deterministic checks for `venue_current`, so only the judge or a human reader can catch them.
- **Speed:** over four minutes for one short answer. The latency includes loading the model. `load_ms` in the log shows how much of it was loading.

**Compromises of the free, local setup**

| Compromise | Effect |
|---|---|
| Small assistant model | May follow the prompt less closely, as seen above |
| Same small model as judge | Less reliable verdicts, and it may be lenient on its own answers |
| 8 GB shared with macOS and other apps | Slow answers, so a full 20-case run may take a long time |

**Next:** compare `load_ms` with `latency_ms`, and try a smaller model if generation itself is slow.

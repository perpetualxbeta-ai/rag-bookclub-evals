# Observations

A log of what running this project on real hardware shows. Newest first.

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

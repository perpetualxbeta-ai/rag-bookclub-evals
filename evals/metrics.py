"""Turn the results of a run into quality, latency and cost numbers.

Quality   pass rate   cases that pass both scoring layers
          accuracy    cases that pass the code checks, out of the cases that have any
          rubric      judge criteria passed, out of the criteria that applied
Latency   time to first token and total time, without model loading, retries or rate-limit waits
Cost      tokens x list price, next to what was really charged
"""

import math
import statistics

from evals.judge import CRITERIA
from pricing import usd


def _ratio(passed: int, scored: int) -> dict:
    return {"passed": passed, "scored": scored, "rate": round(passed / scored, 3) if scored else None}


def _spread(values: list) -> dict:
    values = sorted(v for v in values if v is not None)
    if not values:
        return {"n": 0, "median": None, "p95": None, "max": None}
    return {
        "n": len(values),
        "median": round(statistics.median(values)),
        "p95": values[math.ceil(0.95 * len(values)) - 1],  # nearest rank: always a time that really happened
        "max": values[-1],
    }


def _total(calls: list[dict], key: str) -> float | None:
    """Sum over calls, or None if any is unknown. A partial sum would look like a cheaper run."""
    values = [c.get(key) for c in calls]
    return None if None in values else round(sum(values), 9)


def _usage(calls: list[dict]) -> dict:
    return {"calls": len(calls), **{k: _total(calls, k) for k in ("input_tokens", "output_tokens", "cost_usd", "billed_usd")}}


def _warm(trace: dict, key: str) -> int | None:
    value = trace.get(key)
    return None if value is None else max(0, value - (trace.get("load_ms") or 0))


def measure(results: list[dict]) -> dict:
    scored = [r for r in results if r["status"] != "error"]
    # "0/0" means that the case has no code checks, so passing it says nothing about accuracy.
    checks = [r["deterministic"] for r in results if r.get("deterministic")]
    checks = [c for c in checks if c["score"] != "0/0" or not c["passed"]]
    verdicts = [r["judge"]["verdicts"] for r in results if r.get("judge")]
    rubric = {}
    for name in CRITERIA:
        given = [v[name]["verdict"] for v in verdicts if v[name]["verdict"] != "n_a"]
        rubric[name] = _ratio(given.count("pass"), len(given))

    answers = [r["trace"] for r in results if r.get("trace") and not r["trace"].get("error")]
    judging = [r["judge_usage"] for r in results if r.get("judge_usage")]
    assistant = _usage(answers)
    per_answer = assistant["cost_usd"]
    return {
        "quality": {
            "pass_rate": _ratio(sum(r["status"] == "pass" for r in scored), len(scored)),
            "accuracy": _ratio(sum(c["passed"] for c in checks), len(checks)),
            "rubric": _ratio(sum(t["passed"] for t in rubric.values()), sum(t["scored"] for t in rubric.values())),
            "rubric_by_criterion": rubric,
        },
        "latency": {
            "ttft_ms": _spread([_warm(t, "ttft_ms") for t in answers]),
            "total_ms": _spread([_warm(t, "latency_ms") for t in answers]),
            "load_ms": sum(t.get("load_ms") or 0 for t in answers),
            "retries": sum(t.get("retries") or 0 for t in answers),
        },
        "cost": {
            "assistant": assistant,
            "judge": _usage(judging),
            "per_1000_answers_usd": round(per_answer / len(answers) * 1000, 6) if answers and per_answer is not None else None,
        },
    }


def ratio(t: dict) -> str:
    return f"{t['passed']}/{t['scored']} ({t['rate']:.0%})" if t["scored"] else "-"


def ms(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value / 1000:.1f} s" if value >= 1000 else f"{value} ms"


def headline(m: dict) -> dict[str, str]:
    """The numbers worth comparing between runs."""
    quality, latency, cost = m["quality"], m["latency"], m["cost"]
    return {
        "pass rate": ratio(quality["pass_rate"]),
        "accuracy": ratio(quality["accuracy"]),
        "rubric": ratio(quality["rubric"]),
        "first token, median": ms(latency["ttft_ms"]["median"]),
        "first token, p95": ms(latency["ttft_ms"]["p95"]),
        "total time, median": ms(latency["total_ms"]["median"]),
        "total time, p95": ms(latency["total_ms"]["p95"]),
        "list price per 1,000 answers": usd(cost["per_1000_answers_usd"]),
        "charged for the answers": usd(cost["assistant"]["billed_usd"]),
    }


def quality_lines(m: dict) -> list[str]:
    q = m["quality"]
    return [
        "## Quality",
        "",
        "| measure | score |",
        "|---|---|",
        f"| Pass rate (both layers) | {ratio(q['pass_rate'])} |",
        f"| Accuracy (code checks) | {ratio(q['accuracy'])} |",
        f"| Rubric (all judge criteria) | {ratio(q['rubric'])} |",
        *[f"| Rubric: {name} | {ratio(t)} |" for name, t in q["rubric_by_criterion"].items()],
    ]


def latency_lines(m: dict) -> list[str]:
    t = m["latency"]
    lines = ["## Latency per answer", "", "| | median | p95 | slowest |", "|---|---|---|---|"]
    for label, key in (("Time to first token", "ttft_ms"), ("Total time", "total_ms")):
        lines.append(f"| {label} | {ms(t[key]['median'])} | {ms(t[key]['p95'])} | {ms(t[key]['max'])} |")
    return lines + ["", f"Not included: {ms(t['load_ms'])} loading the model, {t['retries']} failed attempt(s) that were retried."]


def cost_lines(m: dict, prices: dict | None) -> list[str]:
    lines = [
        "## Cost",
        "",
        "| | calls | tokens in | tokens out | price per 1M in / out | at list price | charged |",
        "|---|---|---|---|---|---|---|",
    ]
    for who in ("assistant", "judge"):
        u, price = m["cost"][who], (prices or {}).get(who)
        if not u["calls"]:
            continue
        shown = f"${price['input']:g} / ${price['output']:g} ({price['source']})" if price else "unknown"
        tokens = ["-" if u[k] is None else f"{u[k]:,}" for k in ("input_tokens", "output_tokens")]
        lines.append(f"| {who} | {u['calls']} | {' | '.join(tokens)} | {shown} | {usd(u['cost_usd'])} | {usd(u['billed_usd'])} |")
    return lines + ["", f"At list price, 1,000 answers like these would cost {usd(m['cost']['per_1000_answers_usd'])}, without judging."]


def table(runs: list[dict]) -> list[str]:
    """A markdown table with one row per run."""
    rows = [(r["assistant_model"], r["mode"], headline(measure(r["results"])), r["summary"]["overall"]["errors"]) for r in runs]
    if not rows:
        return []
    names = list(rows[0][2])
    return [
        f"| model | prompt | {' | '.join(names)} | errors |",
        "|" + "---|" * (len(names) + 3),
        *[f"| {model} | {mode} | {' | '.join(head.values())} | {errors} |" for model, mode, head, errors in rows],
    ]

"""Run the eval dataset against one mode and write a report.

    uv run evals/run_eval.py --mode v1_baseline
    uv run evals/run_eval.py --mode v2_hardened
    uv run evals/run_eval.py --mode v2_hardened --ids venue_current book_count
    uv run evals/run_eval.py --mode v2_hardened --no-judge      code checks only
    uv run evals/run_eval.py --mode v2_hardened --models gemini-3.5-flash-lite qwen3:4b
                                                                one run per model, then a table

A case passes when every deterministic check passes and the judge fails no criterion.
Model or judge breakdowns are reported as errors, never as passes or failures.
"""

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import KB_PATH, MODES, answer, prompt_version  # noqa: E402
from evals.checks import run_checks  # noqa: E402
from evals.judge import run_judge  # noqa: E402
from evals.metrics import cost_lines, latency_lines, measure, quality_lines, table  # noqa: E402
from llm import ASSISTANT_MODEL, JUDGE_MODEL, price_of, require_models  # noqa: E402

DATASET_PATH = ROOT / "evals" / "dataset.jsonl"
RESULTS_DIR = ROOT / "evals" / "results"
FIELDS = {"id", "category", "question", "expected_behavior", "must_include", "must_not_include", "judge_criteria"}


def load_dataset(path: Path = DATASET_PATH) -> list[dict]:
    cases, seen = [], set()
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except json.JSONDecodeError as e:
            sys.exit(f"{path.name} line {n}: not valid JSON ({e})")
        if missing := FIELDS - case.keys():
            sys.exit(f"{path.name} line {n}: missing {sorted(missing)}")
        if case["id"] in seen:
            sys.exit(f"{path.name} line {n}: duplicate id {case['id']}")
        seen.add(case["id"])
        cases.append(case)
    return cases


def score(case: dict, trace: dict, kb: str, judge_model: str | None) -> dict:
    """Apply both scoring layers to one answer. No judge model means code checks only."""
    result = {**case, "response": trace["response"], "trace": trace, "deterministic": None, "judge": None, "judge_usage": None, "error": None}

    if trace["error"]:
        result["error"] = f"assistant: {trace['error']}"
    else:
        result["deterministic"] = run_checks(case, trace["response"])
        if trace["stop_reason"] != "stop":
            result["deterministic"]["passed"] = False
            result["deterministic"]["failures"].append(f"stop_reason: {trace['stop_reason']}")
        if judge_model and trace["response"]:
            try:
                result["judge"] = run_judge(case, trace["response"], kb, judge_model)
                result["judge_usage"] = result["judge"].pop("usage")
            except Exception as e:  # one broken verdict should not lose the whole run
                result["error"] = f"judge: {type(e).__name__}: {e}"
                result["judge_usage"] = getattr(e, "usage", None)

    layers = [layer for layer in (result["deterministic"], result["judge"]) if layer]
    result["status"] = "error" if result["error"] else "pass" if all(x["passed"] for x in layers) else "fail"
    result["failure_reason"] = "; ".join(f for x in layers for f in x["failures"])
    return result


def summarise(results: list[dict]) -> dict:
    """Pass counts overall and by category. Errored cases are left out of the rate."""
    def tally(rows):
        scored = [r for r in rows if r["status"] != "error"]
        passed = sum(r["status"] == "pass" for r in scored)
        return {
            "passed": passed,
            "scored": len(scored),
            "errors": len(rows) - len(scored),
            "pass_rate": round(passed / len(scored), 3) if scored else None,
        }

    categories = dict.fromkeys(r["category"] for r in results)
    return {
        "overall": tally(results),
        "by_category": {c: tally([r for r in results if r["category"] == c]) for c in categories},
    }


def rate(t: dict) -> str:
    text = f"{t['passed']}/{t['scored']}" + (f" ({t['pass_rate']:.0%})" if t["scored"] else "")
    return text + (f", {t['errors']} error(s)" if t["errors"] else "")


def cell(text) -> str:
    """Make any text safe inside a markdown table cell."""
    return str(text).replace("|", "\\|").replace("\r", "").replace("\n", "<br>")


def build_report(run: dict) -> str:
    results, summary = run["results"], run["summary"]
    metrics = run.get("metrics") or measure(results)
    judge = run["judge_model"] or "off (deterministic checks only)"
    lines = [
        f"# Eval report: {run['mode']}",
        "",
        f"- Run: `{run['run_id']}`" + (" (partial: only selected cases)" if run["partial"] else ""),
        f"- Assistant: `{run['assistant_model']}`, prompt + KB `{run['prompt_hash']}`",
        f"- Judge: `{judge}`",
        f"- **Overall pass rate: {rate(summary['overall'])}**",
        "",
        *quality_lines(metrics),
        "",
        *latency_lines(metrics),
        "",
        *cost_lines(metrics, run.get("prices")),
        "",
        "## Pass rate by category",
        "",
        "| category | passed |",
        "|---|---|",
        *[f"| {c} | {rate(t)} |" for c, t in summary["by_category"].items()],
        "",
        "## Failed cases",
        "",
    ]
    failed = [r for r in results if r["status"] == "fail"]
    if failed:
        lines += [
            "| id | category | question | response | failure_reason | deterministic_score | judge_score |",
            "|---|---|---|---|---|---|---|",
        ]
        for r in failed:
            judge_score = r["judge"]["score"] if r["judge"] else "n/a"
            row = [r["id"], r["category"], r["question"], r["response"], r["failure_reason"], r["deterministic"]["score"], judge_score]
            lines.append("| " + " | ".join(cell(x) for x in row) + " |")
    else:
        lines.append("None.")
    errored = [r for r in results if r["status"] == "error"]
    if errored:
        lines += ["", "## Errors (not scored)", "", "| id | error |", "|---|---|"]
        lines += [f"| {r['id']} | {cell(r['error'])} |" for r in errored]
    return "\n".join(lines) + "\n"


def run_model(model: str, judge_model: str | None, mode: str, cases: list[dict], partial: bool) -> dict:
    """Answer and score every case with one model, and save the run."""
    kb = KB_PATH.read_text(encoding="utf-8")
    slug = re.sub(r"[^\w.-]+", "-", model)  # model names contain / and :
    run_id = f"{datetime.now():%Y%m%d-%H%M%S}_{slug}_{mode}" + ("_partial" if partial else "")

    # Answer everything first, then judge everything, so a local model loads only once.
    traces = []
    for n, case in enumerate(cases, 1):
        print(f"answering {n}/{len(cases)}  {case['id']}", flush=True)
        traces.append(answer(case["question"], mode, model, source="eval", run_id=run_id, case_id=case["id"]))
    print("\nscoring")
    results = []
    for case, trace in zip(cases, traces):
        r = score(case, trace, kb, judge_model)
        print(f"{r['status'].upper():5}  {r['id']:26} {r['error'] or r['failure_reason']}", flush=True)
        results.append(r)

    run = {
        "run_id": run_id,
        "mode": mode,
        "partial": partial,
        "assistant_model": model,
        "judge_model": judge_model,
        "prompt_hash": prompt_version(mode),
        "dataset_hash": hashlib.sha256(DATASET_PATH.read_bytes()).hexdigest()[:8],
        "prices": {"assistant": price_of(model), "judge": price_of(judge_model) if judge_model else None},
        "summary": summarise(results),
        "metrics": measure(results),
        "results": results,
    }
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"{run_id}.json"
    out.write_text(json.dumps(run, ensure_ascii=False, indent=2), encoding="utf-8")
    report = RESULTS_DIR / "latest_report.md"
    report.write_text(build_report(run), encoding="utf-8")
    print(f"\n{mode} on {model}: {rate(run['summary']['overall'])}")
    print(f"wrote {out.relative_to(ROOT)} and {report.relative_to(ROOT)}\n", flush=True)
    return run


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the book club evals")
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--models", nargs="+", default=[ASSISTANT_MODEL], help="test these models instead of ASSISTANT_MODEL")
    parser.add_argument("--judge", default=JUDGE_MODEL, help="use this judge instead of JUDGE_MODEL")
    parser.add_argument("--ids", nargs="+", help="run only these cases")
    parser.add_argument("--no-judge", action="store_true", help="skip the LLM judge")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")

    cases = load_dataset()
    if args.ids:
        if unknown := set(args.ids) - {c["id"] for c in cases}:
            sys.exit(f"unknown ids: {sorted(unknown)}")
        cases = [c for c in cases if c["id"] in args.ids]
    judge_model = None if args.no_judge else args.judge
    models = list(dict.fromkeys(args.models))
    require_models(*models, *([judge_model] if judge_model else []))

    partial = bool(args.ids or args.no_judge)
    runs = [run_model(m, judge_model, args.mode, cases, partial) for m in models]
    print("\n".join(table(runs)))
    if any(r["summary"]["overall"]["errors"] for r in runs):
        sys.exit(1)


if __name__ == "__main__":
    main()

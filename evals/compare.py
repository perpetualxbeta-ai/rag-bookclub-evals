"""Diff the latest full v1_baseline run against the latest full v2_hardened run.

    uv run evals/compare.py
    uv run evals/compare.py path/to/old.json path/to/new.json

Partial runs (--ids or --no-judge) are skipped unless you name them.
"""

import json
import sys
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def latest(mode: str) -> Path:
    files = sorted(RESULTS_DIR.glob(f"*_{mode}.json"))
    if not files:
        sys.exit(f"No full {mode} run found. Run: uv run evals/run_eval.py --mode {mode}")
    return files[-1]


def pct(t: dict | None) -> str:
    return f"{t['passed']}/{t['scored']} ({t['pass_rate']:.0%})" if t and t["scored"] else "-"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    paths = [Path(p) for p in sys.argv[1:]]
    if len(paths) not in (0, 2):
        sys.exit("Give two result files, or none to use the latest of each mode.")
    old, new = (json.loads(p.read_text(encoding="utf-8")) for p in paths or map(latest, ("v1_baseline", "v2_hardened")))

    print(f"old: {old['run_id']}\nnew: {new['run_id']}\n")
    for key in ("dataset_hash", "assistant_model", "judge_model"):
        if old[key] != new[key]:
            print(f"WARNING: {key} differs ({old[key]} vs {new[key]}), so the runs are not like for like\n")

    old_sum, new_sum = old["summary"], new["summary"]
    print(f"{'category':32}{old['mode']:>16}{new['mode']:>16}")
    for c in dict.fromkeys([*old_sum["by_category"], *new_sum["by_category"]]):
        print(f"{c:32}{pct(old_sum['by_category'].get(c)):>16}{pct(new_sum['by_category'].get(c)):>16}")
    print(f"{'OVERALL':32}{pct(old_sum['overall']):>16}{pct(new_sum['overall']):>16}")

    before = {r["id"]: r for r in old["results"]}
    after = {r["id"]: r for r in new["results"]}
    groups = {"REGRESSIONS (pass -> fail)": [], "Fixed (fail -> pass)": [], "Still failing": [], "Not comparable (error or missing)": []}
    for case_id in dict.fromkeys([*before, *after]):
        a = before.get(case_id, {}).get("status", "missing")
        b = after.get(case_id, {}).get("status", "missing")
        if not {a, b} <= {"pass", "fail"}:
            groups["Not comparable (error or missing)"].append(f"{case_id} ({a} -> {b})")
        elif (a, b) == ("pass", "fail"):
            groups["REGRESSIONS (pass -> fail)"].append(f"{case_id}: {after[case_id]['failure_reason']}")
        elif (a, b) == ("fail", "pass"):
            groups["Fixed (fail -> pass)"].append(case_id)
        elif b == "fail":
            groups["Still failing"].append(f"{case_id}: {after[case_id]['failure_reason']}")
    for title, items in groups.items():
        print(f"\n{title}: {len(items)}")
        for item in items:
            print(f"  - {item}")


if __name__ == "__main__":
    main()

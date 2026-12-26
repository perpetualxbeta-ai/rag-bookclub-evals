"""Rank every model you have run, on quality, latency and cost.

    uv run evals/leaderboard.py

Uses the latest full run of each model and prompt. Only runs that share the newest run's
dataset and judge are ranked, because scores from different judges are not comparable.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.metrics import measure, table  # noqa: E402

RESULTS_DIR = ROOT / "evals" / "results"


def pick(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """Split runs (oldest first) into the ones to rank, best first, and the ones that do not compare."""
    latest = {(r["assistant_model"], r["mode"]): r for r in runs}
    newest = runs[-1]
    alike = [r for r in latest.values() if all(r[k] == newest[k] for k in ("dataset_hash", "judge_model"))]

    def rank(run: dict) -> tuple:
        m = measure(run["results"])
        cost, time = m["cost"]["per_1000_answers_usd"], m["latency"]["total_ms"]["median"]
        worst = float("inf")
        return (-(m["quality"]["pass_rate"]["rate"] or 0), worst if cost is None else cost, worst if time is None else time)

    return sorted(alike, key=rank), [r for r in latest.values() if r not in alike]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in RESULTS_DIR.glob("*.json")]
    runs = sorted((r for r in runs if not r["partial"]), key=lambda r: r["run_id"])
    if not runs:
        sys.exit("No full runs found. Run: uv run evals/run_eval.py --mode v2_hardened")
    ranked, skipped = pick(runs)
    lines = [
        "# Leaderboard",
        "",
        f"Judge: `{runs[-1]['judge_model']}`. Ranked by pass rate, then list price, then total time.",
        "",
        *table(ranked),
    ]
    if skipped:
        lines += ["", "Left out, because the judge or the dataset differs from the newest run:", ""]
        lines += [f"- `{r['run_id']}` (judge `{r['judge_model']}`)" for r in skipped]
    text = "\n".join(lines) + "\n"
    (RESULTS_DIR / "leaderboard.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

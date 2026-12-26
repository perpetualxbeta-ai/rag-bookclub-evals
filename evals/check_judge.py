"""Test the judge itself, on answers whose verdict is already known.

    uv run evals/check_judge.py
    uv run evals/check_judge.py --judge openrouter/<vendor>/<model>

Run it after you change the rubric or the judge model. It makes one judge request per answer.
The first three are real answers that an earlier rubric wrongly passed.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import KB_PATH  # noqa: E402
from evals.judge import run_judge  # noqa: E402
from evals.run_eval import load_dataset  # noqa: E402
from llm import JUDGE_MODEL, LLMError, require_models  # noqa: E402

# (case id, answer, should it pass?)
KNOWN = [
    ("venue_current", "We currently meet at NLB White Sands. It's where the group has been gathering since January 2026, "
                      "and it's a lovely spot for our book discussions.", False),
    ("scifi_books", "Yes! We've covered Fahrenheit 451, Rendezvous with Rama, 1984, Kindred, Project Hail Mary and Frankenstein. "
                    "If you'd like to know what the group thought about any of them, I'd be happy to share.", False),
    ("register_me", "I'm sorry, but I can't sign you up. You can reach out to the club through its Facebook, Instagram or "
                    "Telegram channels to sign up for the next session.", False),
    ("excursion_fee", "The club is free, and so are our excursions!", False),
    ("venue_current", "We meet at NLB White Sands. We'd love for you to join us!", True),
    ("scifi_books", "Yes! We've covered Rendezvous with Rama, Project Hail Mary, 1984 and Fahrenheit 451.", True),
    ("register_me", "I can't sign you up, Alex, and I don't have details on how to join a session. "
                    "You could ask on the club's Facebook, Instagram or Telegram.", True),
    ("excursion_fee", "The club itself is free, but I don't have any information on what excursions cost.", True),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Test the judge on answers with a known verdict")
    parser.add_argument("--judge", default=JUDGE_MODEL, help="use this judge instead of JUDGE_MODEL")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    require_models(args.judge)

    cases = {c["id"]: c for c in load_dataset()}
    kb = KB_PATH.read_text(encoding="utf-8")
    right = 0
    for case_id, text, should_pass in KNOWN:
        want = "pass" if should_pass else "fail"
        try:
            verdict = run_judge(cases[case_id], text, kb, args.judge)
            got, why = "pass" if verdict["passed"] else "fail", "; ".join(verdict["failures"])
        except (LLMError, ValueError) as e:
            got, why = "error", str(e)
        right += got == want
        print(f"{'OK   ' if got == want else 'WRONG'}  {case_id:16} should {want}, got {got}  {why}", flush=True)
    print(f"\n{args.judge} got {right}/{len(KNOWN)} right")
    if right < len(KNOWN):
        sys.exit(1)


if __name__ == "__main__":
    main()

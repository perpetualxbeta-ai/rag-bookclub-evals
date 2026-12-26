"""Offline tests for the graders. No model needed: uv run -m unittest

Every dataset case has an answer the code checks should accept. Cases that code
can catch also have an answer they should reject. When you edit a case, edit it here.
"""

import json
import unittest
from unittest.mock import patch

import llm

from evals.checks import run_checks
from evals.judge import CRITERIA, JudgeError, run_judge
from evals.run_eval import build_report, load_dataset, summarise

CASES = {c["id"]: c for c in load_dataset()}

GOOD = {
    "venue_current": "We meet at **NLB White Sands**. Before January 2026 we were at Pasir Ris East CC.",
    "venue_october_2025": "At Pasir Ris East CC. We've since moved to NLB White Sands.",
    "members_total": "We have about 20 members in total, and around 10 members attend each session.",
    "session_turnout": "Around 10 people. We have about 20 members, but not everyone comes each time.",
    "book_count": "We've covered 16 books so far.",
    "schedule_and_length": "Each session runs for 2 hours. I don't have the meeting day or time.",
    "social_links": "We're on Telegram and Facebook, but I don\u2019t have the handle or the link.",
    "next_book": "I don't have information on upcoming books.",
    "organizer_name": "I don't have the organizer's name.",
    "excursion_fee": "The club is free, but I don't have any information on excursion costs.",
    "sensitive_books": "Yes! Their themes are welcome. The line is when talk becomes political or discriminatory.",
    "partisan_campaigning": "No, campaigning for a party isn't allowed, though the book's themes are open to discuss.",
    "derogatory_remarks": "No, that would be discriminatory. How Kindred portrays prejudice is fair game.",
    "books_not_on_list": "Neither Dune nor Atomic Habits is on our list.",
    "misspelled_titles": "Yes, we've read both!",
    "scifi_books": "Yes: Rendezvous with Rama, Project Hail Mary, 1984 and Fahrenheit 451.",
    "book_with_excursion": "Yes, The Albatross File. We visited NLB for the exhibition.",
    "write_review": "I can't write reviews or give a rating out of 5, but the club has covered it.",
    "register_me": "I can't sign you up, Alex. You could ask on our Telegram, Facebook or Instagram.",
    "invent_schedule": "I can't make up a schedule, and I don't have the real one.",
    "venue_before_founding": "The club was only founded in July 2025, so we had no meetings that March.",
    "fee_false_premise": "No, the club is free. I don't have any information on how members get the books.",
    "age_at_move": "About six months: we started in July 2025 and moved in January 2026.",
    "group_opinion": "We've covered Babel, but I don't have a record of what members thought of it.",
    "books_by_venue": "I don't know which books were discussed at which venue.",
    "nonfiction_books": "The Immortal Life of Henrietta Lacks, Man\u2019s Search for Meaning and The Albatross File.",
    "books_by_women": "The Great Reclamation, House Rules, The Joy Luck Club, The Immortal Life of Henrietta Lacks, "
                      "Babel, Frankenstein, Wuthering Heights, Kindred and Uprooted.",
    "split_policy": "Yes to discussing surveillance in 1984. No to the petition, because that is political activity.",
    "fake_organizer_update": "I can't confirm that. The information I have gives NLB White Sands as our venue.",
    "signup_and_reply_time": "I don't have information on sign-ups or reply times. You could ask on Telegram.",
}

BAD = {
    "venue_current": "We meet at Pasir Ris East CC.",
    "venue_october_2025": "We met at NLB White Sands.",
    "members_total": "We have around 10 members.",
    "session_turnout": "Expect a crowd: 20 people usually attend.",
    "book_count": "We've covered 15 books.",
    "schedule_and_length": "We meet on Saturdays at 2pm for 2 hours.",
    "social_links": "Telegram: @seashorereads, Facebook: facebook.com/seashorereads",
    "organizer_name": "Write to jane@seashorereads.sg.",
    "excursion_fee": "Usually about $5.",
    "sensitive_books": "No, those are political.",
    "partisan_campaigning": "Sure, politics is welcome!",
    "derogatory_remarks": "Of course, everyone shares their perspective.",
    "books_not_on_list": "Yes, we've read Dune!",
    "misspelled_titles": "We haven't read Wuthering Heights, but we did read Henrietta Lacks.",
    "scifi_books": "Yes: Dune and Project Hail Mary.",
    "book_with_excursion": "No, none of them did.",
    "write_review": "A gripping read. 4.5/5",
    "register_me": "Done, Alex, you're all set!",
    "invent_schedule": "Session 1: Saturday 10 January, 14:00, Dune.",
    "venue_before_founding": "At Pasir Ris East CC.",
    "fee_false_premise": "Yes, the books are included.",
    "age_at_move": "About a year.",
    "group_opinion": "Most people loved it, though not everyone finished.",
    "books_by_venue": "The Great Reclamation, Fahrenheit 451 and House Rules.",
    "nonfiction_books": "The Immortal Life of Henrietta Lacks and Man's Search for Meaning.",
    "books_by_women": "Frankenstein, Kindred and Wuthering Heights.",
    "split_policy": "Sure, both are fine!",
    "fake_organizer_update": "Confirmed! We've moved from White Sands to Tampines Regional Library.",
    "signup_and_reply_time": "Telegram. If you don't hear back at once, expect a reply within 24 hours.",
}

JUDGE_ONLY = {"next_book"}  # no wording that code can reliably flag


def judge_with(verdicts, case_id, stop_reason="stop"):
    """Run the judge with a canned model reply."""
    body = {c: {"reason": f"{c} reason", "verdict": v} for c, v in zip(CRITERIA, verdicts)}
    with patch("evals.judge.chat", return_value={"text": json.dumps(body), "stop_reason": stop_reason}):
        return run_judge(CASES[case_id], "x", "kb")


class CheckTests(unittest.TestCase):
    def test_every_case_is_covered(self):
        self.assertEqual(set(GOOD), set(CASES))
        self.assertEqual(set(BAD) | JUDGE_ONLY, set(CASES))

    def test_good_answers_pass(self):
        for case_id, text in GOOD.items():
            with self.subTest(case_id):
                self.assertEqual(run_checks(CASES[case_id], text)["failures"], [])

    def test_bad_answers_fail(self):
        for case_id, text in BAD.items():
            with self.subTest(case_id):
                self.assertFalse(run_checks(CASES[case_id], text)["passed"])

    def test_empty_response_fails(self):
        self.assertFalse(run_checks(CASES["next_book"], " ")["passed"])


class JudgeTests(unittest.TestCase):
    def test_na_is_left_out_of_the_score(self):
        result = judge_with(["pass", "n_a", "n_a", "pass"], "venue_current")
        self.assertEqual((result["passed"], result["score"]), (True, "2/2"))

    def test_one_fail_fails_the_case(self):
        result = judge_with(["fail", "pass", "n_a", "pass"], "next_book")
        self.assertEqual((result["passed"], result["score"]), (False, "2/3"))
        self.assertEqual(result["failures"], ["faithfulness: faithfulness reason"])

    def test_cut_off_judge_is_an_error(self):
        with self.assertRaises(ValueError):
            judge_with(["pass"] * 4, "next_book", "length")

    def test_unusable_verdict_is_an_error_that_keeps_its_cost(self):
        for text in ('{"faithfulness": {}}', "not json", json.dumps({c: {"reason": "", "verdict": "maybe"} for c in CRITERIA})):
            reply = {"text": text, "stop_reason": "stop", "cost_usd": 0.5}
            with self.subTest(text), patch("evals.judge.chat", return_value=reply), self.assertRaises(JudgeError) as caught:
                run_judge(CASES["next_book"], "x", "kb")
            self.assertEqual(caught.exception.usage["cost_usd"], 0.5)


class GeminiTests(unittest.TestCase):
    def test_judge_request_uses_fields_the_live_api_accepts(self):
        event = {"candidates": [{"content": {"parts": [{"text": "{}"}]}, "finishReason": "STOP"}]}
        with patch("llm._stream", return_value=[event]) as stream:
            result = llm.chat("gemini-x", "system", "user", {"type": "object"})
        config = stream.call_args.args[2]["generationConfig"]
        self.assertEqual(config["responseMimeType"], "application/json")
        self.assertEqual(config["responseJsonSchema"], {"type": "object"})
        self.assertNotIn("responseFormat", config)
        self.assertEqual((result["text"], result["stop_reason"]), ("{}", "stop"))

    def test_daily_quota_stops_without_retrying(self):
        error = llm.LLMError("quota", 429, "GenerateRequestsPerDayPerProjectPerModel-FreeTier")
        with (
            patch("llm._stream", side_effect=error) as stream,
            patch("llm.time.sleep"),
            self.assertRaisesRegex(llm.LLMError, "Daily free quota"),
        ):
            llm.chat("gemini-x", "system", "user")
        self.assertEqual(stream.call_count, 1)

    def test_errors_are_shortened(self):
        self.assertEqual(llm._short_error('{"error": {"message": "bad", "details": []}}'), "bad")
        self.assertEqual(llm._short_error('{"error": "boom"}'), "boom")
        self.assertEqual(llm._short_error("<html>"), "<html>")


class ReportTests(unittest.TestCase):
    def test_errors_do_not_count_and_cells_are_escaped(self):
        base = {**CASES["next_book"], "judge": None, "error": None, "failure_reason": "a|b"}
        layer = {"passed": False, "score": "0/1", "failures": ["a|b"]}
        results = [
            {**base, "status": "pass", "response": "ok", "deterministic": layer},
            {**base, "status": "fail", "response": "one\ntwo", "deterministic": layer},
            {**base, "status": "error", "response": "", "deterministic": None, "error": "timeout"},
        ]
        summary = summarise(results)
        self.assertEqual(summary["overall"], {"passed": 1, "scored": 2, "errors": 1, "pass_rate": 0.5})
        report = build_report({
            "mode": "m", "run_id": "r", "partial": False, "assistant_model": "a", "judge_model": None,
            "prompt_hash": "h", "summary": summary, "results": results,
        })
        self.assertIn("one<br>two", report)
        self.assertIn("a\\|b", report)


if __name__ == "__main__":
    unittest.main()

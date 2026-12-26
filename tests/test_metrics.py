"""Offline tests for streaming, timing, prices and the numbers built from them."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import date
from pathlib import Path
from unittest.mock import patch

import app
import llm
from evals import compare, leaderboard, run_eval
from evals.metrics import cost_lines, headline, measure
from pricing import cost_usd, file_price, openrouter_price, usd
from tests import fake_llm


class FakeServerCase(unittest.TestCase):
    def setUp(self):
        self.server = fake_llm.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.waits = []
        for name, value in {
            "OLLAMA_URL": self.server.url, "GEMINI_URL": self.server.url, "OPENROUTER_URL": self.server.url,
            "GEMINI_RPM": 1e9, "OPENROUTER_FREE_RPM": 1e9, "RETRY_WAITS": (0.4,), "GEMINI_PAID": False,
            "_openrouter_catalogue": None,
        }.items():
            patcher = patch.object(llm, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        env = patch.dict("os.environ", {"GEMINI_API_KEY": "test", "OPENROUTER_API_KEY": "test"})
        env.start()
        self.addCleanup(env.stop)

    def chat(self, model, *args):
        with redirect_stdout(io.StringIO()):
            return llm.chat(model, "system", "user", *args)


class StreamTests(FakeServerCase):
    def test_every_provider_times_the_first_visible_token(self):
        for model in ("local:1b", "gemini-3.5-flash-lite", "openrouter/acme/chat"):
            with self.subTest(model):
                reply = self.chat(model)
                self.assertEqual((reply["text"], reply["stop_reason"]), ("Hello there", "stop"))
                self.assertGreaterEqual(reply["ttft_ms"], 140)  # hidden reasoning does not count as the first token
                self.assertGreaterEqual(reply["latency_ms"] - reply["ttft_ms"], 140)

    def test_hidden_reasoning_is_billed_as_output(self):
        reply = self.chat("gemini-3.5-flash-lite")
        self.assertEqual((reply["input_tokens"], reply["output_tokens"], reply["reasoning_tokens"]), (100, 50, 30))
        self.assertAlmostEqual(reply["cost_usd"], (100 * 0.30 + 50 * 2.50) / 1e6)
        self.assertEqual(reply["billed_usd"], 0)
        with patch.object(llm, "GEMINI_PAID", True):
            reply = self.chat("gemini-3.5-flash-lite")
        self.assertEqual(reply["billed_usd"], reply["cost_usd"])

    def test_openrouter_reports_its_own_charge(self):
        reply = self.chat("openrouter/acme/chat")
        self.assertAlmostEqual(reply["cost_usd"], (100 * 1 + 50 * 4) / 1e6)
        self.assertEqual((reply["billed_usd"], reply["served_model"]), (0.0002, "acme/chat"))

    def test_ollama_is_free_and_reports_loading(self):
        reply = self.chat("local:1b")
        self.assertEqual((reply["cost_usd"], reply["billed_usd"], reply["load_ms"]), (0, 0, 50))

    def test_openrouter_judge_must_support_schemas(self):
        self.chat("openrouter/acme/chat:free", {"type": "object"})
        path, body = self.server.requests[-1]
        self.assertEqual((path, body["model"]), ("/chat/completions", "acme/chat:free"))
        self.assertEqual(body["response_format"]["json_schema"]["schema"], {"type": "object"})
        self.assertTrue(body["provider"]["require_parameters"])
        self.assertNotIn("seed", body)

    def test_retry_time_is_not_counted_as_latency(self):
        self.server.failures = [(503, {"error": {"code": 503, "message": "busy"}})]
        reply = self.chat("gemini-3.5-flash-lite")
        self.assertEqual(reply["retries"], 1)
        self.assertLess(reply["latency_ms"], 650)  # the 400 ms wait would push it past 700

    def test_failure_after_the_stream_started(self):
        self.server.failures = [(200, {"error": {"code": 502, "message": "lost"}, "choices": [{"finish_reason": "error"}]})]
        self.assertEqual(self.chat("openrouter/acme/chat")["retries"], 1)

    def test_a_reply_that_stops_early_is_an_error(self):
        cut = {
            "local:1b": {"message": {"content": "Hel"}, "done": False},
            "gemini-3.5-flash-lite": {"candidates": [{"content": {"parts": [{"text": "Hel"}]}}]},
            "openrouter/acme/chat": {"choices": [{"delta": {"content": "Hel"}}]},
        }
        for model, event in cut.items():
            self.server.failures = [(200, event)]
            with self.subTest(model), self.assertRaisesRegex(llm.LLMError, "ended early"):
                self.chat(model)

    def test_blocked_gemini_prompt(self):
        self.server.failures = [(200, {"promptFeedback": {"blockReason": "SAFETY"}})]
        reply = self.chat("gemini-3.5-flash-lite")
        self.assertEqual((reply["text"], reply["stop_reason"], reply["ttft_ms"]), ("", "blocked: SAFETY", None))

    def test_openrouter_daily_limit_stops_without_retrying(self):
        self.server.free_left = 0
        self.server.failures = [(429, {"error": {"code": 429, "message": "Rate limit exceeded"}})]
        with self.assertRaisesRegex(llm.LLMError, "daily limit"):
            self.chat("openrouter/acme/chat:free")
        self.assertEqual(len(self.server.requests), 1)

    def test_openrouter_model_names(self):
        self.assertEqual(llm._openrouter_id("openrouter/acme/chat:free"), "acme/chat:free")
        self.assertEqual(llm._openrouter_id("openrouter/free"), "openrouter/free")
        self.assertFalse(llm.is_openrouter("hf.co/acme/chat"))  # Ollama names can contain slashes too


class PriceTests(unittest.TestCase):
    def test_dated_prices_switch_on_the_day(self):
        self.assertEqual(file_price("gemini-3.8-flash", date(2026, 12, 31))["input"], 0.75)
        self.assertEqual(file_price("gemini-3.8-flash", date(2027, 1, 1))["input"], 1.50)

    def test_unknown_is_not_free(self):
        self.assertIsNone(file_price("gemini-unheard-of"))
        self.assertIsNone(cost_usd(None, 1, 1))
        self.assertIsNone(cost_usd({"input": 1, "output": 1}, None, 1))
        self.assertIsNone(openrouter_price("openrouter/auto", {"openrouter/auto": {"pricing": {"prompt": "-1", "completion": "-1"}}}))
        self.assertEqual((usd(None), usd(0)), ("unknown", "$0"))

    def test_free_variant_uses_the_paid_price(self):
        catalogue = {m["id"]: m for m in fake_llm.CATALOGUE}
        self.assertEqual(openrouter_price("acme/chat:free", catalogue)["output"], 4)
        del catalogue["acme/chat"]
        self.assertEqual(openrouter_price("acme/chat:free", catalogue)["output"], 0)


def result(status="pass", checks="1/1", verdicts=("pass", "n_a", "n_a", "pass"), **trace):
    trace = {"error": None, "ttft_ms": 100, "latency_ms": 200, "input_tokens": 10, "output_tokens": 5, "cost_usd": 0.001, "billed_usd": 0, **trace}
    names = ("faithfulness", "abstention", "policy_nuance", "completeness_conciseness")
    a, b = checks.split("/")
    return {
        "status": status, "trace": trace, "deterministic": {"passed": a == b, "score": checks, "failures": []},
        "judge": {"verdicts": {n: {"verdict": v} for n, v in zip(names, verdicts)}},
        "judge_usage": {"input_tokens": 1, "output_tokens": 1, "cost_usd": 0.002, "billed_usd": 0},
    }


class MeasureTests(unittest.TestCase):
    def test_quality(self):
        q = measure([result(), result("fail", "1/2"), result("fail", "0/0", ("fail", "pass", "n_a", "pass"))])["quality"]
        self.assertEqual((q["pass_rate"]["passed"], q["pass_rate"]["scored"]), (1, 3))
        self.assertEqual((q["accuracy"]["passed"], q["accuracy"]["scored"]), (1, 2))  # 0/0 has no checks
        self.assertEqual((q["rubric"]["passed"], q["rubric"]["scored"]), (6, 7))
        self.assertEqual(q["rubric_by_criterion"]["policy_nuance"]["rate"], None)

    def test_latency_leaves_out_loading(self):
        t = measure([result(), result(ttft_ms=5100, latency_ms=5200, load_ms=5000), result(ttft_ms=300, latency_ms=900)])["latency"]
        self.assertEqual((t["ttft_ms"]["median"], t["ttft_ms"]["max"], t["total_ms"]["p95"], t["load_ms"]), (100, 300, 900, 5000))

    def test_cost(self):
        c = measure([result(), result(cost_usd=0.003)])["cost"]
        self.assertEqual((c["assistant"]["cost_usd"], c["judge"]["cost_usd"], c["per_1000_answers_usd"]), (0.004, 0.004, 2))
        self.assertIsNone(measure([result(), result(cost_usd=None)])["cost"]["assistant"]["cost_usd"])

    def test_runs_saved_before_these_metrics_existed(self):
        old = result()
        del old["judge_usage"]
        old["trace"] = {"error": None, "latency_ms": 200, "load_ms": None, "input_tokens": 10, "output_tokens": 5}
        m = measure([old])
        self.assertEqual((headline(m)["first token, median"], headline(m)["total time, median"]), ("-", "200 ms"))
        self.assertIn("unknown", "\n".join(cost_lines(m, None)))


class EndToEndTests(FakeServerCase):
    def test_eval_compare_and_leaderboard(self):
        with tempfile.TemporaryDirectory(dir=run_eval.ROOT) as folder:
            folder = Path(folder)
            with (
                patch.object(run_eval, "RESULTS_DIR", folder), patch.object(compare, "RESULTS_DIR", folder),
                patch.object(leaderboard, "RESULTS_DIR", folder), patch.object(app, "LOG_PATH", folder / "logs" / "runs.jsonl"),
                patch.object(fake_llm, "FIRST", 0.01), patch.object(fake_llm, "REST", 0.01),
                patch("sys.stdout", io.TextIOWrapper(io.BytesIO(), encoding="utf-8")) as out,
            ):
                models = ["local:1b", "gemini-3.5-flash-lite", "openrouter/acme/chat:free"]
                for mode in app.MODES:
                    with patch("sys.argv", ["run_eval.py", "--mode", mode, "--judge", "gemini-3.5-flash-lite", "--models", *models]):
                        run_eval.main()
                for tool in (compare, leaderboard):
                    with patch("sys.argv", [tool.__name__]):
                        tool.main()
                out.flush()
                printed = out.buffer.getvalue().decode()
            runs = [json.loads(p.read_text()) for p in folder.glob("*.json")]
            self.assertEqual(len(runs), 6)
            for run in runs:
                self.assertEqual(run["summary"]["overall"]["errors"], 0)
                self.assertEqual(run["metrics"]["cost"]["judge"]["calls"], len(run_eval.load_dataset()))
                self.assertGreater(run["metrics"]["cost"]["judge"]["cost_usd"], 0)
            self.assertIn("## Latency per answer", (folder / "latest_report.md").read_text())
            self.assertEqual((folder / "leaderboard.md").read_text().count("| v2_hardened |"), 3)
            self.assertNotIn("WARNING", printed)


if __name__ == "__main__":
    unittest.main()

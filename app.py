"""Seashore Reads Book Club assistant.

    uv run app.py                                 chat (v2_hardened)
    uv run app.py --mode v1_baseline              chat with the baseline prompt
    uv run app.py -q "Where do you meet?"         ask one question and exit

Each question is answered on its own, with no memory of earlier ones. That keeps
the chat identical to what the evals test, and makes every log line a full trace.
"""

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from datetime import date, datetime
from pathlib import Path

import anthropic
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
KB_PATH = ROOT / "data" / "bookclub_kb.md"
PROMPT_DIR = ROOT / "prompts"
LOG_PATH = ROOT / "logs" / "runs.jsonl"
MODES = ("v1_baseline", "v2_hardened")

load_dotenv(ROOT / ".env")
ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL") or "claude-haiku-5-5"

_log_lock = threading.Lock()  # the eval runner calls answer() from several threads


def get_client() -> anthropic.Anthropic:
    if not os.getenv("ANTHROPIC_API_KEY"):
        sys.exit("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
    return anthropic.Anthropic(max_retries=4)


def build_system_prompt(mode: str) -> str:
    template = (PROMPT_DIR / f"{mode}.md").read_text(encoding="utf-8")
    kb = KB_PATH.read_text(encoding="utf-8")
    return template.replace("{today}", date.today().isoformat()).replace("{kb}", kb)


def prompt_version(mode: str) -> str:
    """Short hash of prompt + KB, so a log line can be tied to the text that produced it."""
    text = (PROMPT_DIR / f"{mode}.md").read_text(encoding="utf-8") + KB_PATH.read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def answer(client, question: str, mode: str, **log_extra) -> dict:
    """Ask the assistant one question, log the trace, and return it."""
    trace = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "version": mode,
        "prompt_hash": prompt_version(mode),
        "model": ASSISTANT_MODEL,
        "question": question,
        "response": "",
        "stop_reason": None,
        "latency_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "error": None,
        **log_extra,
    }
    start = time.perf_counter()
    try:
        # No temperature: current Claude models reject sampling parameters.
        # max_tokens is generous because it also has to cover the model's thinking.
        reply = client.messages.create(
            model=ASSISTANT_MODEL,
            max_tokens=4096,
            system=build_system_prompt(mode),
            messages=[{"role": "user", "content": question}],
        )
        trace["response"] = "".join(b.text for b in reply.content if b.type == "text").strip()
        trace["stop_reason"] = reply.stop_reason
        trace["input_tokens"] = reply.usage.input_tokens
        trace["output_tokens"] = reply.usage.output_tokens
    except anthropic.APIError as e:
        trace["error"] = f"{type(e).__name__}: {e}"
    trace["latency_ms"] = round((time.perf_counter() - start) * 1000)

    with _log_lock:
        LOG_PATH.parent.mkdir(exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps(trace, ensure_ascii=False) + "\n")
    return trace


def show(trace: dict) -> None:
    print(f"\n{trace['error'] or trace['response'] or '(empty response)'}")
    print(
        f"\n[{trace['version']} | {trace['latency_ms']} ms | "
        f"{trace['input_tokens']} in / {trace['output_tokens']} out | {trace['stop_reason']}]\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seashore Reads Book Club assistant")
    parser.add_argument("--mode", choices=MODES, default="v2_hardened")
    parser.add_argument("-q", "--question", help="ask one question and exit")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    client = get_client()

    if args.question:
        trace = answer(client, args.question, args.mode, source="chat")
        show(trace)
        sys.exit(1 if trace["error"] else 0)

    mode = args.mode
    print(f"Seashore Reads assistant [{mode}]. Commands: /mode v1_baseline, /mode v2_hardened, /quit")
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text in ("/quit", "/exit"):
            break
        if text.startswith("/mode"):
            choice = text.removeprefix("/mode").strip()
            if choice in MODES:
                mode = choice
                print(f"mode is now {mode}")
            else:
                print(f"usage: /mode {' or '.join(MODES)}")
            continue
        show(answer(client, text, mode, source="chat"))


if __name__ == "__main__":
    main()

"""Seashore Reads Book Club assistant.

    uv run app.py                                 chat (v2_hardened)
    uv run app.py --mode v1_baseline              chat with the baseline prompt
    uv run app.py --model openrouter/<vendor>/<model>:free
    uv run app.py -q "Where do you meet?"         ask one question and exit

Each question is answered on its own, with no memory of earlier ones. That keeps
the chat identical to what the evals test, and makes every log line a full trace.
"""

import argparse
import hashlib
import json
import sys
from datetime import date, datetime
from pathlib import Path

from llm import ASSISTANT_MODEL, LLMError, chat, require_models
from pricing import usd

ROOT = Path(__file__).resolve().parent
KB_PATH = ROOT / "data" / "bookclub_kb.md"
PROMPT_DIR = ROOT / "prompts"
LOG_PATH = ROOT / "logs" / "runs.jsonl"
MODES = ("v1_baseline", "v2_hardened")


def build_system_prompt(mode: str) -> str:
    template = (PROMPT_DIR / f"{mode}.md").read_text(encoding="utf-8")
    kb = KB_PATH.read_text(encoding="utf-8")
    return template.replace("{today}", date.today().isoformat()).replace("{kb}", kb)


def prompt_version(mode: str) -> str:
    """Short hash of prompt + KB, so a log line can be tied to the text that produced it."""
    text = (PROMPT_DIR / f"{mode}.md").read_text(encoding="utf-8") + KB_PATH.read_text(encoding="utf-8")
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def answer(question: str, mode: str, model: str = ASSISTANT_MODEL, **log_extra) -> dict:
    """Ask the assistant one question, log the trace, and return it."""
    trace = {
        "timestamp": datetime.now().astimezone().isoformat(timespec="seconds"),
        "version": mode,
        "prompt_hash": prompt_version(mode),
        "model": model,
        "question": question,
        "response": "",
        "stop_reason": None,
        "ttft_ms": None,  # chat() in llm.py explains these fields
        "latency_ms": None,
        "load_ms": None,
        "input_tokens": None,
        "output_tokens": None,
        "cost_usd": None,
        "billed_usd": None,
        "error": None,
        **log_extra,
    }
    try:
        reply = chat(model, build_system_prompt(mode), question)
        trace["response"] = reply.pop("text")
        trace.update(reply)
    except LLMError as e:
        trace["error"] = str(e)

    LOG_PATH.parent.mkdir(exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(trace, ensure_ascii=False) + "\n")
    return trace


def show(trace: dict) -> None:
    print(f"\n{trace['error'] or trace['response'] or '(empty response)'}")
    print(
        f"\n[{trace['version']} | first token {trace['ttft_ms']} ms, total {trace['latency_ms']} ms | "
        f"{trace['input_tokens']} in / {trace['output_tokens']} out | {usd(trace['cost_usd'])} at list price, "
        f"{usd(trace['billed_usd'])} charged | {trace['stop_reason']}]\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Seashore Reads Book Club assistant")
    parser.add_argument("--mode", choices=MODES, default="v2_hardened")
    parser.add_argument("--model", default=ASSISTANT_MODEL, help="use this model instead of ASSISTANT_MODEL")
    parser.add_argument("-q", "--question", help="ask one question and exit")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    require_models(args.model)

    if args.question:
        trace = answer(args.question, args.mode, args.model, source="chat")
        show(trace)
        sys.exit(1 if trace["error"] else 0)

    mode = args.mode
    print(f"Seashore Reads assistant [{mode}] on {args.model}. Commands: /mode v1_baseline, /mode v2_hardened, /quit")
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
        show(answer(text, mode, args.model, source="chat"))


if __name__ == "__main__":
    main()

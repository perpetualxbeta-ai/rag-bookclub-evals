"""Talks to a local Ollama server. Free, and nothing leaves your computer."""

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

OLLAMA_URL = (os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL") or "qwen3.5:4b"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "qwen3.5:9b"

# temperature 0 and a fixed seed make reruns as repeatable as a local model allows.
# num_ctx is set because Ollama silently cuts off prompts that exceed its context size.
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 8192, "num_predict": 2048}


class LLMError(Exception):
    """Ollama could not be reached, or it rejected the request."""


def _call(path: str, body: dict | None = None, timeout: int = 600) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(OLLAMA_URL + path, data, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as e:
        raise LLMError(f"Ollama returned {e.code}: {e.read().decode(errors='replace')}") from e
    except (OSError, ValueError) as e:  # refused, timed out, or not JSON
        raise LLMError(f"No usable reply from Ollama at {OLLAMA_URL}: {e}") from e


def chat(model: str, system: str, user: str, schema: dict | None = None) -> dict:
    """Send one question. `schema` forces the reply to be JSON of that shape."""
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "think": False,  # much faster, and small models rarely need it for this task
        "options": OPTIONS,
    }
    if schema:
        body["format"] = schema
    reply = _call("/api/chat", body)
    return {
        "text": reply["message"]["content"].strip(),
        "stop_reason": reply.get("done_reason"),  # "stop" is normal, "length" means cut off
        "input_tokens": reply.get("prompt_eval_count"),
        "output_tokens": reply.get("eval_count"),
        "load_ms": round(reply.get("load_duration", 0) / 1e6),
    }


def require_models(*models: str) -> None:
    """Exit with a clear message if Ollama is not running or a model is not downloaded."""
    try:
        installed = [m["name"] for m in _call("/api/tags", timeout=10)["models"]]
    except LLMError as e:
        sys.exit(f"{e}\nIs Ollama running? Open the Ollama app, or run: ollama serve")
    missing = [m for m in dict.fromkeys(models) if m not in installed and f"{m}:latest" not in installed]
    if missing:
        print("These models are not downloaded yet:")
        for m in missing:
            print(f"    ollama pull {m}")
        print(f"\nYou already have: {', '.join(installed) or 'none'}")
        sys.exit("Pull the missing ones, or name models you already have in .env (see .env.example).")
    print(f"Using {' and '.join(dict.fromkeys(models))}. The first reply is slow while the model loads.", flush=True)

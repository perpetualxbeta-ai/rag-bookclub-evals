"""Model calls. The model name decides where a request goes:

    gemini-...        Google's Gemini API (free tier, needs GEMINI_API_KEY)
    anything else     a local Ollama model (free, nothing leaves your computer)
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent / ".env")

ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL") or "gemini-3.5-flash-lite"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "gemini-3.5-flash-lite"

OLLAMA_URL = (os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
GEMINI_URL = (os.getenv("GEMINI_URL") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
GEMINI_RPM = float(os.getenv("GEMINI_RPM") or 9)  # stay under the free tier's requests per minute

# Temperature 0 and a fixed seed make reruns as repeatable as the model allows.
TEMPERATURE, SEED, MAX_OUTPUT_TOKENS = 0, 42, 2048
RETRY_WAITS = (15, 30, 60)  # seconds, when Gemini is busy or rate limited

_last_gemini_call = 0.0


class LLMError(Exception):
    """The model could not be reached, or it rejected the request."""

    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body  # the full error reply


def is_gemini(model: str) -> bool:
    return model.startswith("gemini")


def _short_error(text: str) -> str:
    """Pull the message out of an error reply: Gemini nests it, Ollama does not."""
    try:
        error = json.loads(text)["error"]
        return error["message"] if isinstance(error, dict) else str(error)
    except (ValueError, KeyError, TypeError):
        return text


def _request(name: str, url: str, body: dict | None = None, headers: dict | None = None, timeout: int = 600) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        raise LLMError(f"{name} returned {e.code}: {_short_error(text)}", e.code, text) from e
    except (OSError, ValueError) as e:  # refused, timed out, or not JSON
        raise LLMError(f"No usable reply from {name} at {url}: {e}") from e


def chat(model: str, system: str, user: str, schema: dict | None = None) -> dict:
    """Send one question. `schema` forces the reply to be JSON of that shape.

    Returns text, stop_reason ("stop" is normal, "length" means cut off), token
    counts, latency_ms (without any rate-limit waiting) and load_ms (Ollama only).
    """
    return (_chat_gemini if is_gemini(model) else _chat_ollama)(model, system, user, schema)


def _chat_ollama(model: str, system: str, user: str, schema: dict | None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": False,
        "think": False,  # much faster, and small models rarely need it for this task
        "options": {
            "temperature": TEMPERATURE,
            "seed": SEED,
            "num_predict": MAX_OUTPUT_TOKENS,
            "num_ctx": 8192,  # Ollama silently cuts off prompts that exceed its context size
        },
    }
    if schema:
        body["format"] = schema
    start = time.perf_counter()
    reply = _request("Ollama", f"{OLLAMA_URL}/api/chat", body)
    return {
        "text": reply["message"]["content"].strip(),
        "stop_reason": reply.get("done_reason"),
        "input_tokens": reply.get("prompt_eval_count"),
        "output_tokens": reply.get("eval_count"),
        "latency_ms": round((time.perf_counter() - start) * 1000),
        "load_ms": round(reply.get("load_duration", 0) / 1e6),
    }


def _gemini_headers() -> dict:
    return {"x-goog-api-key": os.getenv("GEMINI_API_KEY", "")}


def _chat_gemini(model: str, system: str, user: str, schema: dict | None) -> dict:
    global _last_gemini_call
    config = {"temperature": TEMPERATURE, "seed": SEED, "maxOutputTokens": MAX_OUTPUT_TOKENS}
    if schema:
        # Not responseFormat: Google's guide shows it, but the live API rejects that example.
        config["responseMimeType"] = "application/json"
        config["responseJsonSchema"] = schema
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": config,
    }
    for wait in (*RETRY_WAITS, None):
        time.sleep(max(0.0, _last_gemini_call + 60 / GEMINI_RPM - time.monotonic()))
        _last_gemini_call = time.monotonic()
        start = time.perf_counter()
        try:
            reply = _request("Gemini", f"{GEMINI_URL}/models/{model}:generateContent", body, _gemini_headers(), 120)
            break
        except LLMError as e:
            if e.status == 429 and "PerDay" in e.body:
                raise LLMError(f"Daily free quota for {model} is used up. It resets at midnight Pacific time.", 429) from e
            if e.status not in (429, 500, 503) or wait is None:
                raise
            print(f"  Gemini is busy or rate limited ({e.status}), retrying in {wait}s", flush=True)
            time.sleep(wait)
    latency_ms = round((time.perf_counter() - start) * 1000)

    # A blocked prompt comes back with no candidates. A blocked answer has no text.
    candidate = (reply.get("candidates") or [{}])[0]
    parts = candidate.get("content", {}).get("parts", [])
    reason = candidate.get("finishReason") or f"blocked: {reply.get('promptFeedback', {}).get('blockReason')}"
    usage = reply.get("usageMetadata", {})
    return {
        "text": "".join(p.get("text", "") for p in parts if not p.get("thought")).strip(),
        "stop_reason": {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, reason),
        "input_tokens": usage.get("promptTokenCount"),
        "output_tokens": usage.get("candidatesTokenCount"),
        "latency_ms": latency_ms,
        "load_ms": None,
    }


def require_models(*models: str) -> None:
    """Exit with a clear message if a model cannot be used."""
    models = tuple(dict.fromkeys(models))
    gemini = [m for m in models if is_gemini(m)]
    local = [m for m in models if not is_gemini(m)]
    if gemini:
        _require_gemini(gemini)
    if local:
        _require_ollama(local)
    print(f"Using {' and '.join(models)}.", flush=True)
    if local:
        print("The first local reply is slow while the model loads.", flush=True)


def _require_gemini(models: list[str]) -> None:
    if not os.getenv("GEMINI_API_KEY"):
        sys.exit("GEMINI_API_KEY is not set. Get a free key at https://aistudio.google.com/apikey and put it in .env.")
    for m in models:
        try:
            _request("Gemini", f"{GEMINI_URL}/models/{m}", headers=_gemini_headers(), timeout=30)
        except LLMError as e:
            sys.exit(f"Cannot use {m}. Check GEMINI_API_KEY and the model name in .env.\n{e}")


def _require_ollama(models: list[str]) -> None:
    try:
        installed = [m["name"] for m in _request("Ollama", f"{OLLAMA_URL}/api/tags", timeout=10)["models"]]
    except LLMError as e:
        sys.exit(f"{e}\nIs Ollama running? Open the Ollama app, or run: ollama serve")
    missing = [m for m in models if m not in installed and f"{m}:latest" not in installed]
    if missing:
        print("These models are not downloaded yet:")
        for m in missing:
            print(f"    ollama pull {m}")
        print(f"\nYou already have: {', '.join(installed) or 'none'}")
        sys.exit("Pull the missing ones, or name models you already have in .env (see .env.example).")

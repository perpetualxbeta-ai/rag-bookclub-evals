"""Model calls. The model name decides where a request goes:

    gemini-...                   Google's Gemini API (free tier, needs GEMINI_API_KEY)
    openrouter/<vendor>/<model>  OpenRouter (free and paid models, needs OPENROUTER_API_KEY)
    anything else                a local Ollama model (free, nothing leaves your computer)

Every reply is streamed, because time to first token cannot be measured any other way.
"""

import http.client
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from dotenv import load_dotenv

from pricing import cost_usd, file_price, openrouter_price

load_dotenv(Path(__file__).resolve().parent / ".env")

ASSISTANT_MODEL = os.getenv("ASSISTANT_MODEL") or "gemini-3.5-flash-lite"
JUDGE_MODEL = os.getenv("JUDGE_MODEL") or "gemini-3.5-flash-lite"

OLLAMA_URL = (os.getenv("OLLAMA_URL") or "http://127.0.0.1:11434").rstrip("/")
GEMINI_URL = (os.getenv("GEMINI_URL") or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
GEMINI_RPM = float(os.getenv("GEMINI_RPM") or 9)  # stay under the free tier's requests per minute
GEMINI_PAID = (os.getenv("GEMINI_BILLING") or "free").strip().lower() == "paid"
OPENROUTER_URL = (os.getenv("OPENROUTER_URL") or "https://openrouter.ai/api/v1").rstrip("/")
OPENROUTER_FREE_RPM = float(os.getenv("OPENROUTER_FREE_RPM") or 18)  # free models allow 20 a minute

# Temperature 0 and a fixed seed make reruns as repeatable as the model allows.
TEMPERATURE, SEED, MAX_OUTPUT_TOKENS = 0, 42, 2048
RETRY_WAITS = (15, 30, 60)  # seconds, when a hosted model is busy or rate limited
RETRY_STATUSES = (429, 500, 502, 503)

_last_call: dict[str, float] = {}  # per provider, for pacing
_openrouter_catalogue: dict[str, dict] | None = None


class LLMError(Exception):
    """The model could not be reached, or it rejected the request."""

    def __init__(self, message: str, status: int | None = None, body: str = ""):
        super().__init__(message)
        self.status = status
        self.body = body  # the full error reply


def is_gemini(model: str) -> bool:
    return model.startswith("gemini")


def is_openrouter(model: str) -> bool:
    return model.startswith("openrouter/")


def _openrouter_id(model: str) -> str:
    """openrouter/vendor/name -> vendor/name. OpenRouter's own routers, such as openrouter/free, keep their prefix."""
    rest = model.removeprefix("openrouter/")
    return rest if "/" in rest else model


def _short_error(text: str) -> str:
    """Pull the message out of an error reply: Gemini nests it, Ollama does not."""
    try:
        error = json.loads(text)["error"]
        return error["message"] if isinstance(error, dict) else str(error)
    except (ValueError, KeyError, TypeError):
        return text


def _open(name: str, url: str, body: dict | None, headers: dict | None, timeout: int):
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    try:
        return urllib.request.urlopen(request, timeout=timeout)
    except urllib.error.HTTPError as e:
        text = e.read().decode(errors="replace")
        raise LLMError(f"{name} returned {e.code}: {_short_error(text)}", e.code, text) from e


def _request(name: str, url: str, body: dict | None = None, headers: dict | None = None, timeout: int = 600) -> dict:
    try:
        with _open(name, url, body, headers, timeout) as reply:
            return json.load(reply)
    except (OSError, ValueError, http.client.HTTPException) as e:  # refused, timed out, or not JSON
        raise LLMError(f"No usable reply from {name} at {url}: {e}") from e


def _stream(name: str, url: str, body: dict, headers: dict | None = None, timeout: int = 600):
    """Yield each JSON event as it arrives. Reads both server-sent events and Ollama's plain JSON lines."""
    try:
        with _open(name, url, body, headers, timeout) as reply:
            for raw in reply:
                line = raw.decode().strip().removeprefix("data:").strip()
                if line == "[DONE]":
                    return
                if not line.startswith("{"):  # blank lines and ": OPENROUTER PROCESSING" keep-alives
                    continue
                event = json.loads(line)
                if error := event.get("error"):  # the status was already 200 when it failed
                    code = error.get("code") if isinstance(error, dict) else None
                    status = int(code) if str(code).isdigit() else None
                    raise LLMError(f"{name} failed mid-reply: {_short_error(line)}", status, line)
                yield event
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise LLMError(f"No usable reply from {name} at {url}: {e}") from e


class _Reply:
    """Collects streamed text and times it. Create it just before sending the request."""

    def __init__(self):
        self.start = time.perf_counter()
        self.parts: list[str] = []
        self.ttft_ms: int | None = None

    def _elapsed(self) -> int:
        return round((time.perf_counter() - self.start) * 1000)

    def add(self, text: str | None) -> None:
        if text:
            if self.ttft_ms is None:
                self.ttft_ms = self._elapsed()
            self.parts.append(text)

    def finish(self, stop_reason, input_tokens, output_tokens, **extra) -> dict:
        return {
            "text": "".join(self.parts).strip(),
            "stop_reason": stop_reason,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "reasoning_tokens": None,
            "ttft_ms": self.ttft_ms,
            "latency_ms": self._elapsed(),
            "load_ms": None,
            "retries": 0,
            "served_model": None,
            "billed_usd": None,
            **extra,
        }


def chat(model: str, system: str, user: str, schema: dict | None = None) -> dict:
    """Send one question. `schema` forces the reply to be JSON of that shape.

    Returns:
        text
        stop_reason       "stop" is normal, "length" means cut off
        input_tokens, output_tokens    output includes reasoning tokens, which are billed as output
        reasoning_tokens  the hidden part of output_tokens, None if not reported
        ttft_ms           time to the first visible answer text, so hidden reasoning counts as waiting
        latency_ms        time to the end of the reply
        load_ms           part of both times spent loading the model (Ollama only)
        retries           failed attempts before this one. Their time is not in the latency
        served_model      the model that answered, if the provider says
        cost_usd          tokens x list price, None if the price is unknown
        billed_usd        what the provider really charges for this call
    """
    if is_gemini(model):
        reply = _chat_gemini(model, system, user, schema)
    elif is_openrouter(model):
        reply = _chat_openrouter(model, system, user, schema)
    else:
        reply = _chat_ollama(model, system, user, schema)
    reply["cost_usd"] = cost_usd(price_of(model), reply["input_tokens"], reply["output_tokens"])
    if is_gemini(model):
        reply["billed_usd"] = reply["cost_usd"] if GEMINI_PAID else 0.0
    return reply


def price_of(model: str) -> dict | None:
    """USD per 1 million tokens, or None if unknown. prices.json wins over live and default prices."""
    if price := file_price(model):
        return price
    if is_openrouter(model):
        try:
            return openrouter_price(_openrouter_id(model), _catalogue())
        except LLMError:  # a missing price should not lose an answer
            return None
    return None if is_gemini(model) else {"input": 0.0, "output": 0.0, "source": "local"}


def _with_retries(name: str, rpm: float | None, send, out_of_quota) -> dict:
    """Call send(), spaced to `rpm`, and retry when the service is busy.

    `out_of_quota(error)` returns a message when waiting is pointless, otherwise None.
    """
    for attempt, wait in enumerate((*RETRY_WAITS, None)):
        if rpm:
            time.sleep(max(0.0, _last_call.get(name, float("-inf")) + 60 / rpm - time.monotonic()))
            _last_call[name] = time.monotonic()
        try:
            return {**send(), "retries": attempt}
        except LLMError as e:
            if e.status == 429 and (message := out_of_quota(e)):
                raise LLMError(message, 429, e.body) from e
            if e.status not in RETRY_STATUSES or wait is None:
                raise
            print(f"  {name} is busy or rate limited ({e.status}), retrying in {wait}s", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def _chat_ollama(model: str, system: str, user: str, schema: dict | None) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": True,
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
    reply, last = _Reply(), {}
    for last in _stream("Ollama", f"{OLLAMA_URL}/api/chat", body):
        reply.add(last.get("message", {}).get("content"))
    if not last.get("done"):
        raise LLMError("Ollama's reply ended early")
    return reply.finish(
        last.get("done_reason"),
        last.get("prompt_eval_count"),
        last.get("eval_count"),
        load_ms=round(last.get("load_duration", 0) / 1e6),
        billed_usd=0.0,
    )


def _gemini_headers() -> dict:
    return {"x-goog-api-key": os.getenv("GEMINI_API_KEY", "")}


def _chat_gemini(model: str, system: str, user: str, schema: dict | None) -> dict:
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

    def send() -> dict:
        reply, reason, usage, served = _Reply(), None, {}, None
        for event in _stream("Gemini", f"{GEMINI_URL}/models/{model}:streamGenerateContent?alt=sse", body, _gemini_headers(), 120):
            # A blocked prompt comes back with no candidates. A blocked answer has no text.
            candidate = (event.get("candidates") or [{}])[0]
            for part in candidate.get("content", {}).get("parts", []):
                if not part.get("thought"):
                    reply.add(part.get("text"))
            if block := event.get("promptFeedback", {}).get("blockReason"):
                reason = f"blocked: {block}"
            reason = candidate.get("finishReason") or reason
            usage = event.get("usageMetadata") or usage  # each event repeats the running total
            served = event.get("modelVersion") or served
        if not reason:
            raise LLMError("Gemini's reply ended early")
        thoughts = usage.get("thoughtsTokenCount")
        return reply.finish(
            {"STOP": "stop", "MAX_TOKENS": "length"}.get(reason, reason),
            usage.get("promptTokenCount"),
            usage.get("candidatesTokenCount", 0) + (thoughts or 0) if usage else None,
            reasoning_tokens=thoughts,
            served_model=served,
        )

    def out_of_quota(e: LLMError) -> str | None:
        return f"Daily free quota for {model} is used up. It resets at midnight Pacific time." if "PerDay" in e.body else None

    return _with_retries("Gemini", GEMINI_RPM, send, out_of_quota)


def _openrouter_headers() -> dict:
    return {"Authorization": f"Bearer {os.getenv('OPENROUTER_API_KEY', '')}"}


def _catalogue() -> dict[str, dict]:
    """OpenRouter's model list by id, with live prices. Fetched once."""
    global _openrouter_catalogue
    if _openrouter_catalogue is None:
        reply = _request("OpenRouter", f"{OPENROUTER_URL}/models", headers=_openrouter_headers(), timeout=30)
        _openrouter_catalogue = {m["id"]: m for m in reply["data"]}
    return _openrouter_catalogue


def _openrouter_is_free(model: str) -> bool:
    return model.endswith(":free") or model == "openrouter/free"


def _openrouter_free_left() -> int | None:
    """Free-model requests left today, or None if OpenRouter does not say."""
    reply = _request("OpenRouter", f"{OPENROUTER_URL}/key", headers=_openrouter_headers(), timeout=30)
    return ((reply.get("data") or {}).get("free_model_daily_requests") or {}).get("remaining")


def _chat_openrouter(model: str, system: str, user: str, schema: dict | None) -> dict:
    body = {
        "model": _openrouter_id(model),
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "stream": True,
        "temperature": TEMPERATURE,
        "max_tokens": MAX_OUTPUT_TOKENS,
    }
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": "reply", "strict": True, "schema": schema}}
        # Without this, a host that lacks JSON schemas silently ignores the schema. It applies to every
        # parameter sent, so the seed is left out here: many hosts do not support one.
        body["provider"] = {"require_parameters": True}
    else:
        body["seed"] = SEED

    def send() -> dict:
        reply, reason, usage, served = _Reply(), None, {}, None
        for event in _stream("OpenRouter", f"{OPENROUTER_URL}/chat/completions", body, _openrouter_headers(), 300):
            choice = (event.get("choices") or [{}])[0]
            reply.add((choice.get("delta") or {}).get("content"))
            reason = choice.get("finish_reason") or reason
            usage = event.get("usage") or usage  # only on the last event
            served = event.get("model") or served
        if not reason:
            raise LLMError("OpenRouter's reply ended early")
        return reply.finish(
            reason,
            usage.get("prompt_tokens"),
            usage.get("completion_tokens"),
            reasoning_tokens=(usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            served_model=served,
            billed_usd=usage.get("cost"),
        )

    free = _openrouter_is_free(model)

    def out_of_quota(e: LLMError) -> str | None:
        try:
            used_up = free and _openrouter_free_left() == 0
        except LLMError:
            used_up = False
        return "OpenRouter's daily limit for free models is used up. It resets at midnight UTC." if used_up else None

    return _with_retries("OpenRouter", OPENROUTER_FREE_RPM if free else None, send, out_of_quota)


def require_models(*models: str) -> None:
    """Exit with a clear message if a model cannot be used."""
    models = tuple(dict.fromkeys(models))
    gemini = [m for m in models if is_gemini(m)]
    routed = [m for m in models if is_openrouter(m)]
    local = [m for m in models if not is_gemini(m) and not is_openrouter(m)]
    if gemini:
        _require_gemini(gemini)
    if routed:
        _require_openrouter(routed)
    if local:
        _require_ollama(local)
    print(f"Using {' and '.join(models)}.", flush=True)
    for m in models:
        if price_of(m) is None:
            print(f"No price known for {m}, so its cost will show as unknown. You can add it to prices.json.", flush=True)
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


def _require_openrouter(models: list[str]) -> None:
    if not os.getenv("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set. Get a key at https://openrouter.ai/keys and put it in .env.")
    try:
        left = _openrouter_free_left()  # also proves that the key works
        unknown = [m for m in models if _openrouter_id(m) not in _catalogue()]
    except LLMError as e:
        sys.exit(f"Cannot use OpenRouter. Check OPENROUTER_API_KEY in .env.\n{e}")
    if unknown:
        sys.exit(f"OpenRouter has no model called {', '.join(unknown)}. Free ones: https://openrouter.ai/models?max_price=0")
    if left is not None and any(map(_openrouter_is_free, models)):
        print(f"OpenRouter free-model requests left today: {left}", flush=True)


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

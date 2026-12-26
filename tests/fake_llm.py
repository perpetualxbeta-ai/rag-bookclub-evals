"""A local stand-in for Ollama, Gemini and OpenRouter that streams with real pauses.

It copies the documented wire formats. It cannot prove that the live services still use them.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

FIRST, REST = 0.15, 0.15  # seconds before the first token, and from there to the end
CATALOGUE = [
    {"id": "acme/chat", "pricing": {"prompt": "0.000001", "completion": "0.000004"}},
    {"id": "acme/chat:free", "pricing": {"prompt": "0", "completion": "0"}},
]
VERDICT = json.dumps({
    c: {"reason": "ok", "verdict": "pass"} for c in ("faithfulness", "abstention", "policy_nuance", "completeness_conciseness")
})


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def send_json(self, body, status=200):
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def line(self, text):
        data = text.encode() + b"\n"
        self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
        self.wfile.flush()

    def do_GET(self):
        if self.path.endswith("/key"):
            self.send_json({"data": {"free_model_daily_requests": {"remaining": self.server.free_left}}})
        elif self.path.endswith("/api/tags"):
            self.send_json({"models": [{"name": "local:1b"}]})
        else:
            self.send_json({"data": CATALOGUE})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.requests.append((self.path, body))
        if self.server.failures:
            status, reply = self.server.failures.pop(0)
            if status != 200:
                return self.send_json(reply, status)
            script = [json.dumps(reply)]
        elif "/api/chat" in self.path:
            script = self.ollama(VERDICT if "format" in body else "Hello there")
        elif "streamGenerateContent" in self.path:
            script = self.gemini(VERDICT if "responseJsonSchema" in body["generationConfig"] else "Hello there")
        else:
            script = self.openrouter(VERDICT if "response_format" in body else "Hello there")
        self.send_response(200)
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        for item in script:
            time.sleep(item) if isinstance(item, float) else self.line(item)
        self.wfile.write(b"0\r\n\r\n")

    def ollama(self, text):
        yield FIRST
        yield json.dumps({"message": {"content": text[:5]}, "done": False})
        yield REST
        yield json.dumps({"message": {"content": text[5:]}, "done": False})
        yield json.dumps({"message": {"content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 100,
                          "eval_count": 20, "load_duration": 50_000_000})

    def gemini(self, text):
        def event(part, **extra):
            return "data: " + json.dumps({"candidates": [{"content": {"parts": [part]}, **extra}], "modelVersion": "gemini-x-001",
                                          "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 20, "thoughtsTokenCount": 30}})
        yield event({"text": "hidden", "thought": True})
        yield FIRST
        yield event({"text": text[:5]})
        yield ""
        yield REST
        yield event({"text": text[5:]}, finishReason="STOP")

    def openrouter(self, text):
        def event(delta, reason=None, **extra):
            return "data: " + json.dumps({"model": "acme/chat", "choices": [{"delta": delta, "finish_reason": reason}], **extra})
        yield ": OPENROUTER PROCESSING"
        yield event({"content": "", "role": "assistant"})
        yield event({"content": None, "reasoning": "hidden"})
        yield FIRST
        yield event({"content": text[:5]})
        yield REST
        yield event({"content": text[5:]}, "stop")
        yield event({"content": ""}, "stop", usage={"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.0002,
                                                   "completion_tokens_details": {"reasoning_tokens": 30}})
        yield "data: [DONE]"


def start() -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.requests, server.failures, server.free_left = [], [], 40
    server.url = f"http://127.0.0.1:{server.server_port}"
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

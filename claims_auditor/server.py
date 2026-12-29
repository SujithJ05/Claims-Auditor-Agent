"""Web service for hosting: GET /health, and POST /verify with {"claim": "..."}, POST /chat with {"messages": [...]}.

Both POSTs need an X-Api-Key header."""
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import verify_claim
from .chat import reply
from .groq import Groq, LLMError, load_env
from .logs import Log
from .retrieval import Index

ROOT = Path(__file__).resolve().parent.parent
MAX_BODY, MAX_CLAIM = 50_000, 1_000


def _messages(body: dict) -> list:
    """The conversation from the request. Only user and assistant turns: a caller cannot add instructions as system."""
    messages = [{"role": m["role"], "content": m["content"]} for m in body["messages"]]
    if not 0 < len(messages) <= 10 or messages[-1]["role"] != "user" or not all(
            m["role"] in ("user", "assistant") and isinstance(m["content"], str) and 0 < len(m["content"].strip())
            and len(m["content"]) <= 4_000 for m in messages):
        raise ValueError
    return messages


class Handler(BaseHTTPRequestHandler):
    timeout = 30  # drop clients that stall while sending

    def _reply(self, code: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/health":
            return self._reply(200, {"status": "ok"})
        self._reply(404, {"error": "not found"})

    def do_POST(self):
        if self.path not in ("/verify", "/chat"):
            return self._reply(404, {"error": "not found"})
        key = os.environ.get("APP_API_KEY", "")
        sent = self.headers.get("X-Api-Key", "")
        # With no key configured, refuse everyone rather than let anyone spend the Groq quota.
        if not key or not hmac.compare_digest(sent.encode(), key.encode()):
            return self._reply(401, {"error": "missing or wrong X-Api-Key"})
        try:
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= MAX_BODY:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if self.path == "/chat":
                messages, session = _messages(body), str(body.get("session_id", ""))[:64]
            else:
                claim = body["claim"].strip()
                if not 0 < len(claim) <= MAX_CLAIM:
                    raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            shape = '{"messages": [...]}' if self.path == "/chat" else f'{{"claim": "..."}}, at most {MAX_CLAIM} characters'
            return self._reply(400, {"error": f"send {shape}"})
        try:
            index = Index(ROOT / "data" / "evidence")
            path = ROOT / "logs" / "claims_auditor.log"
            if self.path == "/chat":
                # session_id groups the turns of one conversation into a LangSmith thread.
                answer = reply(Groq(), index, messages, Log(path, session or "hosted"),
                               langsmith_extra={"metadata": {"session_id": session}})
                result = {"reply": answer}
            else:
                result = verify_claim(Groq(), index, claim, Log(path, "hosted"))
        except LLMError as error:
            return self._reply(502, {"error": str(error)})
        self._reply(200, result)


def main() -> None:
    load_env(ROOT / ".env")
    port = int(os.environ.get("PORT", 10000))
    print(f"Listening on port {port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    main()

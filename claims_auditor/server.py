"""Web service for hosting: GET /health, and POST /verify with {"claim": "..."} and an X-Api-Key header."""
import hmac
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .agent import verify_claim
from .groq import Groq, LLMError, load_env
from .logs import Log
from .retrieval import Index

ROOT = Path(__file__).resolve().parent.parent
MAX_BODY, MAX_CLAIM = 10_000, 1_000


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
        if self.path != "/verify":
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
            claim = json.loads(self.rfile.read(length))["claim"].strip()
            if not 0 < len(claim) <= MAX_CLAIM:
                raise ValueError
        except (ValueError, KeyError, TypeError, AttributeError):
            return self._reply(400, {"error": f'send {{"claim": "..."}}, at most {MAX_CLAIM} characters'})
        try:
            log = Log(ROOT / "logs" / "claims_auditor.log", "hosted")
            result = verify_claim(Groq(), Index(ROOT / "data" / "evidence"), claim, log)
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

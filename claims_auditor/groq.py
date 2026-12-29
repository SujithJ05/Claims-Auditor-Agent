"""Minimal client for Groq's chat completions API, using only the standard library."""
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from .tracing import traceable

BASE_URL = "https://api.groq.com/openai/v1"
PREFERRED = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b"]


class LLMError(RuntimeError):
    pass


class BadToolCall(LLMError):
    """The model wrote a tool call that Groq could not parse. Asking again usually works."""


def load_env(path: Path) -> None:
    """Read KEY=value lines into the environment, without replacing values already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        name, sep, value = line.partition("=")
        if sep and not name.strip().startswith("#"):
            os.environ.setdefault(name.strip(), value.strip().strip("\"'"))


def _trace_inputs(inputs: dict) -> dict:
    # A copy, because the agent keeps appending to the list while the trace is being sent.
    return {"model": inputs["model"], "messages": list(inputs["messages"])}


def _trace_outputs(outputs) -> dict:
    message, usage, finish = outputs["output"] if isinstance(outputs, dict) else outputs
    return {"messages": [message], "finish_reason": finish,
            "usage_metadata": {"input_tokens": usage.get("prompt_tokens", 0),
                               "output_tokens": usage.get("completion_tokens", 0),
                               "total_tokens": usage.get("total_tokens", 0)}}


class Groq:
    def __init__(self, model: str | None = None):
        self.key = os.environ.get("GROQ_API_KEY", "").strip()
        if not self.key:
            raise LLMError("GROQ_API_KEY is not set. Put it in .env (see .env.example).")
        self.model = model or os.environ.get("GROQ_MODEL") or self._choose_model()

    def _request(self, path: str, body: dict | None = None) -> dict:
        request = urllib.request.Request(
            BASE_URL + path, json.dumps(body).encode() if body else None,
            {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
             "User-Agent": "claims-auditor/1.0"})
        for attempt in range(8):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                detail = error.read().decode(errors="replace")[:300]
                wait = float(error.headers.get("retry-after") or 2 ** attempt)
                # A free key allows only a few requests a minute, so wait and try again.
                if (error.code == 429 and wait <= 90 or error.code >= 500) and attempt < 7:
                    print(f"  (Groq busy, HTTP {error.code}; waiting {wait:.0f} s)", flush=True)
                    time.sleep(wait + 0.5)
                    continue
                kind = BadToolCall if "tool_use_failed" in detail else LLMError
                raise kind(f"Groq HTTP {error.code}: {detail}") from error
            except (urllib.error.URLError, TimeoutError) as error:
                raise LLMError(f"Could not reach Groq: {error}") from error

    def _choose_model(self) -> str:
        available = {m["id"] for m in self._request("/models")["data"]}
        for model in PREFERRED:
            if model in available:
                return model
        raise LLMError(f"Set GROQ_MODEL to one of: {', '.join(sorted(available))}")

    def chat(self, messages: list, **options) -> tuple[dict, dict, str]:
        """Return (assistant message, token usage, finish reason)."""
        return self._complete(model=self.model, messages=messages, options=options,
                              langsmith_extra={"metadata": {"ls_model_name": self.model}})

    @traceable(run_type="llm", name="groq_chat", metadata={"ls_provider": "groq"},
               process_inputs=_trace_inputs, process_outputs=_trace_outputs)
    def _complete(self, model: str, messages: list, options: dict) -> tuple[dict, dict, str]:
        answer = self._request("/chat/completions",
                               {"model": model, "messages": messages, "temperature": 0, **options})
        choice = answer["choices"][0]
        # Keep only the fields the API accepts when the message is sent back.
        message = {"role": "assistant", "content": choice["message"].get("content") or ""}
        if choice["message"].get("tool_calls"):
            message["tool_calls"] = choice["message"]["tool_calls"]
        return message, answer.get("usage") or {}, choice.get("finish_reason")

"""Tests that need no API key: retrieval, guardrails, and the agent loop with a scripted model."""
import json
import sqlite3
import tempfile
import unittest
from contextlib import closing
from pathlib import Path

from claims_auditor.agent import check_verdict, verify_claim
from claims_auditor.logs import Log
from claims_auditor.retrieval import Index

DATA = Path(__file__).resolve().parent.parent / "data"
INDEX = Index(DATA / "evidence")
QUOTE = "certification has not yet been awarded"


def call(name, **args):
    function = {"name": name, "arguments": json.dumps(args)}
    return ({"role": "assistant", "content": "", "tool_calls": [{"id": name, "function": function}]},
            {"prompt_tokens": 10, "completion_tokens": 5}, "tool_calls")


def verdict(quote):
    return call("submit_verdict", verdict="contradicted", reasoning="r",
                citations=[{"chunk_id": "security_overview#3", "quote": quote}], follow_up_questions=[])


class FakeLLM:
    model = "fake"

    def __init__(self, *replies):
        self.replies = iter(replies)

    def chat(self, messages, **options):
        return next(self.replies)


class Tests(unittest.TestCase):
    def test_first_search_finds_labelled_documents(self):
        for g in json.loads((DATA / "gold_claims.json").read_text(encoding="utf-8")):
            found = {c.id.split("#")[0] for c in INDEX.search(g["claim"])}
            if g["docs"]:
                with self.subTest(id=g["id"]):
                    self.assertTrue(found & set(g["docs"]), f"got {found}")

    def test_guardrail(self):
        seen = {"a#1": "Backups go to the United States."}
        ok = {"verdict": "contradicted", "reasoning": "r", "follow_up_questions": [],
              "citations": [{"chunk_id": "a#1", "quote": "go to the  United States"}]}
        self.assertIsNone(check_verdict(ok, seen))
        for citations in ([], "a#1", ["a#1"], [{"chunk_id": "b#1", "quote": "x"}], [{"chunk_id": "a#1", "quote": "EU"}]):
            self.assertIsNotNone(check_verdict({**ok, "citations": citations}, seen))

    def test_invented_quote_is_rejected_then_corrected(self):
        llm = FakeLLM(call("search_evidence", query="ISO 42001"), verdict("we are certified"), verdict(QUOTE))
        result = verify_claim(llm, INDEX, "c", Log(None))
        self.assertEqual(result["citations"][0]["quote"], QUOTE)

    def test_gives_up_cleanly(self):
        silent = ({"role": "assistant", "content": ""}, {}, "stop")
        self.assertEqual(verify_claim(FakeLLM(*[silent] * 8), INDEX, "x", Log(None))["verdict"], "unresolved")

    def test_log_records_the_run_and_a_search_failure(self):
        llm = FakeLLM(call("search_evidence", query="ISO 42001"), call("search_evidence", query="ISO 42001"),
                      verdict(QUOTE))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "agent.log"
            verify_claim(llm, INDEX, "c", Log(path, "s"), fail_search=True)
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            with closing(sqlite3.connect(path.with_suffix(".db"))) as db:
                rows = db.execute("SELECT event, level FROM agent_logs ORDER BY id").fetchall()
        self.assertEqual(rows, [(r["event"], r["level"]) for r in records])
        self.assertEqual([r["event"] for r in records],
                         ["run_started", "llm_call", "tool_call", "llm_call", "tool_call",
                          "llm_call", "citation_check", "run_completed"])
        self.assertEqual([r["level"] for r in records].count("ERROR"), 1)
        self.assertEqual(len({r["run_id"] for r in records}), 1)


if __name__ == "__main__":
    unittest.main()

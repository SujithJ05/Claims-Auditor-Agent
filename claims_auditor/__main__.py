"""Commands: audit (brochure to report), eval (score), review (approve questions), summary (of the log)."""
import argparse
import json
import os
from collections import Counter
from pathlib import Path

from .agent import extract_claims, verify_claim
from .groq import Groq, LLMError, load_env
from .logs import Log
from .retrieval import Index

ROOT = Path(__file__).resolve().parent.parent
DATA, OUT = ROOT / "data", ROOT / "out"
# Kept apart from reports: this is the agent's own application log.
LOG = ROOT / "logs" / "claims_auditor.log"


def write_report(results: list[dict]) -> None:
    lines = ["# Claims audit", "", *(f"- {v}: {n}" for v, n in Counter(r["verdict"] for r in results).items())]
    for r in results:
        lines += ["", f"## {r['claim']}", "", f"**{r['verdict']}**: {r['reasoning']}", ""]
        lines += [f"- `{c['chunk_id']}`: \"{c['quote']}\"" for c in r["citations"]]
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(llm, claims: list[str], session: str, fail: set[int]) -> list[dict]:
    index = Index(DATA / "evidence")
    OUT.mkdir(exist_ok=True)
    results = []
    for i, claim in enumerate(claims, 1):
        results.append(verify_claim(llm, index, claim, Log(LOG, session), fail_search=i in fail))
        print(f"[{i}/{len(claims)}] {results[-1]['verdict']:17} {claim}", flush=True)
        # Saved after every claim so a failure part-way keeps the finished work.
        (OUT / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    write_report(results)
    print(f"Report: {OUT / 'report.md'}\nLog:    {LOG}")
    return results


def evaluate(llm, limit: int | None, session: str, fail: set[int]) -> None:
    gold = json.loads((DATA / "gold_claims.json").read_text(encoding="utf-8"))[:limit]
    results = run(llm, [g["claim"] for g in gold], session, fail)
    wrong = [(g, r) for g, r in zip(gold, results) if g["verdict"] != r["verdict"]]
    print(f"\nVerdict accuracy: {len(gold) - len(wrong)}/{len(gold)}")
    for g, r in wrong:
        print(f"  #{g['id']} expected {g['verdict']}, got {r['verdict']}: {g['claim']}")


def review() -> None:
    path = OUT / "results.json"
    if not path.exists():
        raise SystemExit("No results yet. Run 'audit' or 'eval' first.")
    approved = []
    for r in json.loads(path.read_text(encoding="utf-8")):
        for q in r["follow_up_questions"]:
            if input(f"\n{r['claim']}\n  -> {q}\nInclude? [y/N] ").strip().lower() == "y":
                approved.append(f"- {q}")
    (OUT / "approved_questions.md").write_text("\n".join(approved) + "\n", encoding="utf-8")
    print(f"{len(approved)} approved, saved to {OUT / 'approved_questions.md'}. Nothing is sent.")


def summary() -> None:
    """Count what the log holds, to compare with what a monitoring platform shows."""
    if not LOG.exists():
        raise SystemExit("No log yet. Run 'audit' or 'eval' first.")
    records = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]
    events = Counter(r["event"] for r in records)
    print(f"Log: {LOG}\n{len(records)} lines, {len({r['run_id'] for r in records})} runs")
    for name, n in sorted(events.items()):
        errors = sum(r["event"] == name and r["level"] == "ERROR" for r in records)
        print(f"  {name}: {n} ({errors} errors)")
    for field in ("prompt_tokens", "completion_tokens"):
        print(f"  {field}: {sum(r.get(field) or 0 for r in records)}")
    print(f"  models: {', '.join(sorted({r['model'] for r in records if 'model' in r}))}")
    print(f"  rejected citation checks: {sum(r.get('result') == 'rejected' for r in records)}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="claims_auditor")
    parser.add_argument("command", choices=["audit", "eval", "review", "summary"])
    parser.add_argument("--limit", type=int, help="only the first N claims")
    parser.add_argument("--model", help="Groq model ID")
    parser.add_argument("--fail", type=int, nargs="*", default=[],
                        help="claim numbers whose first search fails on purpose, to test monitoring")
    args = parser.parse_args()

    if args.command == "review":
        return review()
    if args.command == "summary":
        return summary()
    load_env(ROOT / ".env")
    session = f"{args.command}-{os.urandom(4).hex()}"
    try:
        llm = Groq(args.model)
        if args.command == "eval":
            evaluate(llm, args.limit, session, set(args.fail))
        else:
            brochure = (DATA / "brochure.md").read_text(encoding="utf-8")
            claims = extract_claims(llm, brochure, Log(LOG, session))[: args.limit]
            run(llm, claims, session, set(args.fail))
    except LLMError as error:
        raise SystemExit(str(error))


if __name__ == "__main__":
    main()

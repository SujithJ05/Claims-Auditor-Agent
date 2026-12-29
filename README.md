# AI Claims Auditor

An agent with retrieval (RAG) that checks the claims in an AI vendor's brochure against the vendor's own documents. The vendor, product and documents are fictional.

## How it works

1. **Extract** checkable claims from `data/brochure.md`.
2. **Investigate** each claim: the model chooses its own searches over `data/evidence/` (BM25 keyword search).
3. **Judge**: `supported`, `partly_supported`, `contradicted` or `no_evidence`. Code rejects any quote that is not in a section the agent retrieved.
4. **Review**: you approve follow-up questions one by one. Nothing is sent anywhere.

## Setup

Python 3.10 or later, no packages needed to run locally. Copy `.env.example` to `.env` and add your Groq key.

## Run

```powershell
python -m claims_auditor eval --limit 3   # quick check
python -m claims_auditor eval             # all 20 labelled claims, with accuracy
python -m claims_auditor eval --fail 3 9  # make the first search fail for claims 3 and 9
python -m claims_auditor audit            # extract claims from the brochure and check them
python -m claims_auditor review           # approve follow-up questions
python -m claims_auditor summary          # count what is in the log
python -m unittest discover -s tests -t . # no key needed
```

## Hosting on Render

`render.yaml` describes a free web service. Push the project to a Git repository, then in Render choose New > Blueprint.
Render asks for `GROQ_API_KEY` and `LANGSMITH_API_KEY` and generates `APP_API_KEY`, which callers send as `X-Api-Key`.

```powershell
Invoke-RestMethod https://<your-service>.onrender.com/verify -Method Post -Headers @{"X-Api-Key"="<APP_API_KEY>"} -ContentType "application/json" -Body '{"claim":"We are ISO 42001 certified."}'
```

To hold a conversation with the hosted agent, set `APP_API_KEY` in `.env` and run `python chat.py`. `python ask.py` checks single claims.

Runs are traced to the LangSmith project `claims-auditor`. Accounts in the EU region also need `LANGSMITH_ENDPOINT=https://eu.api.smith.langchain.com`.
The local log files are lost whenever a free service restarts or sleeps.

To run the service locally, set `APP_API_KEY` in `.env` and run `python -m claims_auditor.server` (port 10000).
Tracing locally also needs `pip install -r requirements.txt` and the `LANGSMITH_*` values in `.env`.

## Files produced

| File | What it is |
|---|---|
| `logs/claims_auditor.log` | The agent's application log, one JSON object per line. Appended on every run. |
| `logs/claims_auditor.db` | The same log in SQLite, table `agent_logs`, one row per line. Lists are stored as JSON text. |
| `out/report.md` | Verdicts with quotes |
| `out/results.json` | The same, as data |

### Log events

Every line has `timestamp`, `level`, `service`, `agent`, `session_id`, `run_id` and `event`. One run is one claim (or one extraction).

| `event` | Main fields |
|---|---|
| `run_started` | `task`, `input` |
| `llm_call` | `model`, `provider`, `status`, `duration_ms`, `prompt_tokens`, `completion_tokens` |
| `tool_call` | `tool`, `status`, `duration_ms`, `input`, `documents`, `error` |
| `citation_check` | `result` (`passed` or `rejected`), `reason` |
| `run_completed` | `status`, `duration_ms`, `verdict`, `output` |

## Limits

- Claim text and search queries are sent to Groq. The log holds them too, so do not use confidential documents without checking that both are acceptable.
- The documents and labels were written together, so accuracy on this set is optimistic.
- A correct quote does not prove the reasoning is right. A person should read the report.

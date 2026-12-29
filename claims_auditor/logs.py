"""The agent's application log, written twice: a JSON-lines file and a SQLite table."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

# One column per field the agent logs. Fields that an event does not have stay NULL.
COLUMNS = {
    "timestamp": "TEXT", "level": "TEXT", "service": "TEXT", "agent": "TEXT", "session_id": "TEXT",
    "run_id": "TEXT", "event": "TEXT", "task": "TEXT", "status": "TEXT", "model": "TEXT", "provider": "TEXT",
    "duration_ms": "INTEGER", "prompt_tokens": "INTEGER", "completion_tokens": "INTEGER",
    "total_tokens": "INTEGER", "finish_reason": "TEXT", "tool": "TEXT", "input": "TEXT", "documents": "TEXT",
    "output": "TEXT", "verdict": "TEXT", "claims_found": "INTEGER", "result": "TEXT", "reason": "TEXT",
    "error": "TEXT",
}
SCHEMA = ("CREATE TABLE IF NOT EXISTS agent_logs (id INTEGER PRIMARY KEY AUTOINCREMENT, "
          + ", ".join(f"{name} {kind}" for name, kind in COLUMNS.items()) + ")")


def create_database(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(SCHEMA)


class Log:
    """`path` is the text log. The database sits beside it with the .db extension."""

    def __init__(self, path: Path | None, session_id: str = ""):
        self.path, self.session_id = path, session_id
        if path:
            create_database(path.with_suffix(".db"))

    def write(self, event: str, level: str = "INFO", **fields) -> None:
        if not self.path:
            return
        record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "level": level, "service": "claims-auditor", "agent": "AI Claims Auditor",
                  "session_id": self.session_id, "event": event, **fields}
        unknown = set(record) - set(COLUMNS)
        if unknown:
            raise ValueError(f"no database column for: {', '.join(sorted(unknown))}")
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        values = [json.dumps(v) if isinstance(v, (list, dict)) else v for v in record.values()]
        with closing(sqlite3.connect(self.path.with_suffix(".db"))) as db, db:
            db.execute(f"INSERT INTO agent_logs ({', '.join(record)}) VALUES ({', '.join('?' * len(record))})",
                       values)

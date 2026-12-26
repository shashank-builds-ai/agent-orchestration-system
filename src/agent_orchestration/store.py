"""SQLite persistence for runs and their append-only audit trail.

A run is stored as one JSON document (it is always read and written whole,
and the schema is versioned by the code, not by migrations), while events
are real rows so the trail can be queried and can only grow. Every state
change is written before the orchestrator moves on, which is what makes
"pause for a human, restart the process, resume" work.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from .models import Event, Run, utc_now


class RunStore:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    document TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL REFERENCES runs(id),
                    kind TEXT NOT NULL,
                    detail TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS events_by_run ON events(run_id, id);
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    def save(self, run: Run) -> None:
        run.updated_at = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (id, status, document, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    status = excluded.status,
                    document = excluded.document,
                    updated_at = excluded.updated_at
                """,
                (run.id, run.status.value, json.dumps(run.to_dict()), run.created_at, run.updated_at),
            )

    def load(self, run_id: str) -> Run:
        with self._connect() as conn:
            row = conn.execute("SELECT document FROM runs WHERE id = ?", (run_id,)).fetchone()
        if row is None:
            raise KeyError(f"no run {run_id!r}")
        return Run.from_dict(json.loads(row["document"]))

    def list_runs(self, *, limit: int = 20) -> list[Run]:
        # SQLite treats a negative LIMIT as "no limit", so reject anything
        # that is not a positive int instead of silently returning all runs.
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be at least 1")
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT document FROM runs ORDER BY created_at DESC, id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [Run.from_dict(json.loads(r["document"])) for r in rows]

    def record_event(self, run_id: str, kind: str, detail: dict[str, Any] | None = None) -> Event:
        event = Event(run_id=run_id, kind=kind, detail=detail or {})
        with self._connect() as conn:
            cursor = conn.execute(
                "INSERT INTO events (run_id, kind, detail, created_at) VALUES (?, ?, ?, ?)",
                (run_id, kind, json.dumps(event.detail), event.created_at),
            )
            event_id = cursor.lastrowid
        return Event(
            run_id=run_id, kind=kind, detail=event.detail, created_at=event.created_at, id=event_id
        )

    def events(self, run_id: str) -> list[Event]:
        return self.query_events(run_id=run_id)

    def query_events(
        self,
        *,
        run_id: str | None = None,
        kinds: set[str] | None = None,
        since: str | None = None,
        until: str | None = None,
    ) -> list[Event]:
        """Events across runs, in audit order, matching every filter given.

        ``kinds=None`` means all kinds; an empty set matches nothing.
        ``since``/``until`` are inclusive ISO-8601 bounds on
        ``created_at``. This is the query behind the audit export.
        """
        if kinds is not None and not kinds:
            return []
        clauses: list[str] = []
        params: list[Any] = []
        if run_id is not None:
            clauses.append("run_id = ?")
            params.append(run_id)
        if kinds:
            clauses.append(f"kind IN ({', '.join('?' for _ in kinds)})")
            params.extend(sorted(kinds))
        if since is not None:
            clauses.append("created_at >= ?")
            params.append(since)
        if until is not None:
            clauses.append("created_at <= ?")
            params.append(until)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._connect() as conn:
            rows = conn.execute(f"SELECT * FROM events{where} ORDER BY id", params).fetchall()
        return [
            Event(
                run_id=r["run_id"],
                kind=r["kind"],
                detail=json.loads(r["detail"]),
                created_at=r["created_at"],
                id=r["id"],
            )
            for r in rows
        ]

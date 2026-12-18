"""Structured export of the run audit trail as JSON Lines.

The SQLite store is the system of record; this module is the way out of
it. ``audit_records`` flattens events (and, optionally, each run's steps)
into plain dicts joined with their run's goal and status, filtered by
run, run status, event kind, and time window. ``export_audit_log``
writes those records as JSONL -- one JSON object per line -- so the
trail can be shipped to a log pipeline, diffed, or grepped without
opening the database.

Record shape::

    {"record_type": "event", "id": 7, "run_id": "run_...", "kind":
     "step_completed", "created_at": "2026-...", "run_status":
     "completed", "goal": "...", "detail": {...}}

Step records (``include_steps=True``) use ``record_type: "step"`` with
``kind: "step"``, the step's own fields under ``detail``, and the run's
``updated_at`` as ``created_at`` (steps carry no timestamp of their
own). They sort after all event records, grouped by run in creation
order; event records keep audit order (ascending event id).
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TextIO

from .models import Run, RunStatus
from .store import RunStore

STEP_KIND = "step"


def _normalise_status(status: RunStatus | str | None) -> str | None:
    if status is None:
        return None
    value = status.value if isinstance(status, RunStatus) else str(status)
    valid = {s.value for s in RunStatus}
    if value not in valid:
        raise ValueError(f"unknown run status {value!r}; expected one of {sorted(valid)}")
    return value


def audit_records(
    store: RunStore,
    *,
    run_id: str | None = None,
    status: RunStatus | str | None = None,
    kinds: Iterable[str] | None = None,
    since: str | None = None,
    until: str | None = None,
    include_steps: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return audit records matching every filter given.

    ``status`` filters on the run's current status. ``kinds`` filters
    event kinds; the pseudo-kind ``"step"`` in ``kinds`` also turns on
    step records (as does ``include_steps``). ``since``/``until`` are
    inclusive ISO-8601 bounds on ``created_at`` (compared as strings,
    which is exact for the UTC ISO timestamps this system writes).
    ``limit`` caps the total number of records returned.
    """
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    wanted_status = _normalise_status(status)
    kind_set = set(kinds) if kinds is not None else None
    want_steps = include_steps or (kind_set is not None and STEP_KIND in kind_set)
    event_kinds = None if kind_set is None else kind_set - {STEP_KIND}

    events = store.query_events(run_id=run_id, kinds=event_kinds, since=since, until=until)

    # Load each referenced run once, for its goal/status and its steps.
    runs: dict[str, Run] = {}

    def run_for(rid: str) -> Run:
        if rid not in runs:
            runs[rid] = store.load(rid)
        return runs[rid]

    records: list[dict[str, Any]] = []
    for event in events:
        run = run_for(event.run_id)
        if wanted_status is not None and run.status.value != wanted_status:
            continue
        records.append(
            {
                "record_type": "event",
                "id": event.id,
                "run_id": event.run_id,
                "kind": event.kind,
                "created_at": event.created_at,
                "run_status": run.status.value,
                "goal": run.goal,
                "detail": event.detail,
            }
        )

    if want_steps:
        # Step records come from every run matching the run/status/time
        # filters; the event-kind filter does not narrow them further.
        if run_id is not None:
            step_runs = [run_for(run_id)]
        else:
            step_runs = store.list_runs(limit=100_000)
        step_runs.sort(key=lambda r: (r.created_at, r.id))
        for run in step_runs:
            if wanted_status is not None and run.status.value != wanted_status:
                continue
            if since is not None and run.updated_at < since:
                continue
            if until is not None and run.updated_at > until:
                continue
            for step in run.steps:
                records.append(
                    {
                        "record_type": "step",
                        "id": None,
                        "run_id": run.id,
                        "kind": STEP_KIND,
                        "created_at": run.updated_at,
                        "run_status": run.status.value,
                        "goal": run.goal,
                        "detail": step.to_dict(),
                    }
                )

    if limit is not None:
        records = records[:limit]
    return records


def audit_jsonl(store: RunStore, **filters: Any) -> str:
    """The filtered audit trail as a JSONL string (trailing newline)."""
    lines = [json.dumps(record, sort_keys=True) for record in audit_records(store, **filters)]
    return "\n".join(lines) + ("\n" if lines else "")


def export_audit_log(
    store: RunStore, destination: str | Path | TextIO, **filters: Any
) -> int:
    """Write the filtered audit trail as JSONL; return the record count.

    ``destination`` is a filesystem path or an open text stream.
    """
    records = audit_records(store, **filters)
    text = "".join(json.dumps(record, sort_keys=True) + "\n" for record in records)
    if isinstance(destination, (str, Path)):
        Path(destination).expanduser().write_text(text, encoding="utf-8")
    else:
        destination.write(text)
    return len(records)

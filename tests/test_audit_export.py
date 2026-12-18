from __future__ import annotations

import io
import json

import pytest

from agent_orchestration import audit_jsonl, audit_records, export_audit_log
from agent_orchestration.cli import main
from agent_orchestration.models import Run, RunStatus, Step, StepStatus
from agent_orchestration.store import RunStore


@pytest.fixture
def store(tmp_path):
    store = RunStore(tmp_path / "state.db")
    done = Run(
        id="run_done",
        goal="summarise the report",
        status=RunStatus.COMPLETED,
        steps=[
            Step(
                id="s1",
                agent="researcher",
                instruction="find facts",
                status=StepStatus.COMPLETED,
                output="facts",
            )
        ],
    )
    failed = Run(id="run_failed", goal="send the email", status=RunStatus.FAILED, error="boom")
    store.save(done)
    store.save(failed)
    store.record_event("run_done", "run_created", {"goal": done.goal})
    store.record_event("run_done", "step_completed", {"step": "s1"})
    store.record_event("run_done", "run_completed", {"steps": 1})
    store.record_event("run_failed", "run_created", {"goal": failed.goal})
    store.record_event("run_failed", "run_failed", {"error": "boom"})
    return store


def test_records_join_run_metadata_in_audit_order(store):
    records = audit_records(store)
    assert [r["kind"] for r in records] == [
        "run_created",
        "step_completed",
        "run_completed",
        "run_created",
        "run_failed",
    ]
    assert [r["id"] for r in records] == sorted(r["id"] for r in records)
    first = records[0]
    assert first["record_type"] == "event"
    assert first["run_id"] == "run_done"
    assert first["run_status"] == "completed"
    assert first["goal"] == "summarise the report"
    assert first["detail"] == {"goal": "summarise the report"}


def test_filter_by_run_and_kind(store):
    records = audit_records(store, run_id="run_failed")
    assert {r["run_id"] for r in records} == {"run_failed"}
    assert [r["kind"] for r in records] == ["run_created", "run_failed"]

    records = audit_records(store, kinds=["run_created"])
    assert len(records) == 2
    assert {r["kind"] for r in records} == {"run_created"}


def test_filter_by_status_accepts_enum_and_string(store):
    assert {r["run_id"] for r in audit_records(store, status=RunStatus.FAILED)} == {"run_failed"}
    assert {r["run_id"] for r in audit_records(store, status="completed")} == {"run_done"}
    with pytest.raises(ValueError, match="unknown run status"):
        audit_records(store, status="exploded")


def test_filter_by_time_window(store):
    stamps = [r["created_at"] for r in audit_records(store)]
    assert audit_records(store, since="2999-01-01T00:00:00+00:00") == []
    assert len(audit_records(store, until="2999-01-01T00:00:00+00:00")) == 5
    # Inclusive bounds: pinning both ends to one stamp keeps its records.
    pinned = audit_records(store, since=stamps[0], until=stamps[0])
    assert pinned and all(r["created_at"] == stamps[0] for r in pinned)


def test_include_steps_appends_step_records(store):
    records = audit_records(store, include_steps=True)
    steps = [r for r in records if r["record_type"] == "step"]
    assert len(records) == 6
    assert len(steps) == 1
    assert steps[0]["kind"] == "step"
    assert steps[0]["run_id"] == "run_done"
    assert steps[0]["detail"]["id"] == "s1"
    assert steps[0]["detail"]["status"] == "completed"
    assert records[-1] is steps[0]  # steps sort after events


def test_step_pseudo_kind_selects_only_steps(store):
    records = audit_records(store, kinds=["step"])
    assert [r["record_type"] for r in records] == ["step"]
    records = audit_records(store, kinds=["step", "run_failed"])
    assert [r["kind"] for r in records] == ["run_failed", "step"]


def test_limit_caps_records_and_must_be_positive(store):
    assert len(audit_records(store, limit=2)) == 2
    with pytest.raises(ValueError, match="limit must be positive"):
        audit_records(store, limit=0)


def test_jsonl_round_trip_and_file_export(store, tmp_path):
    text = audit_jsonl(store, status="failed")
    lines = text.strip().splitlines()
    assert len(lines) == 2
    assert [json.loads(line)["kind"] for line in lines] == ["run_created", "run_failed"]

    out = tmp_path / "audit.jsonl"
    assert export_audit_log(store, out, include_steps=True) == 6
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert written == audit_records(store, include_steps=True)

    stream = io.StringIO()
    assert export_audit_log(store, stream, run_id="run_done") == 3
    assert len(stream.getvalue().strip().splitlines()) == 3


def test_cli_export_to_file_and_stdout(store, tmp_path, capsys):
    db = str(tmp_path / "state.db")
    out = tmp_path / "cli.jsonl"
    assert main(["--db", db, "export", "--status", "failed", "-o", str(out)]) == 0
    assert "Wrote 2 audit records" in capsys.readouterr().out
    assert len(out.read_text(encoding="utf-8").strip().splitlines()) == 2

    assert main(["--db", db, "export", "--kind", "run_created", "--limit", "1"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["kind"] == "run_created"

    assert main(["--db", db, "export", "--status", "exploded"]) == 1

from __future__ import annotations

import json

import pytest

from agent_orchestration import render_metrics_text, run_metrics, summarise_runs
from agent_orchestration.cli import main
from agent_orchestration.models import Event, Run, RunStatus, Step, StepStatus
from agent_orchestration.store import RunStore


def _run(run_id, status, steps=(), created="2026-01-01T00:00:00+00:00",
         updated="2026-01-01T00:00:10+00:00"):
    return Run(id=run_id, goal=f"goal {run_id}", status=status,
               steps=list(steps), created_at=created, updated_at=updated)


def _step(step_id, agent="analyst", tool=None, status=StepStatus.COMPLETED):
    return Step(id=step_id, agent=agent, instruction="do it", tool=tool, status=status)


@pytest.fixture
def runs_and_events():
    done = _run("run_done", RunStatus.COMPLETED, steps=[
        _step("s1", tool="calculator"),
        _step("s2", agent="writer", tool="save_note"),
        _step("s3", agent="writer"),  # no tool: excluded from tool stats
    ], updated="2026-01-01T00:00:30+00:00")
    failed = _run("run_failed", RunStatus.FAILED, steps=[
        _step("s1", tool="calculator", status=StepStatus.FAILED),
        _step("s2", agent="writer", tool="save_note", status=StepStatus.SKIPPED),
    ], updated="2026-01-01T00:00:10+00:00")
    waiting = _run("run_waiting", RunStatus.WAITING_APPROVAL, steps=[
        _step("s1", agent="writer", tool="save_note",
              status=StepStatus.WAITING_APPROVAL),
    ], created="2026-01-02T00:00:00+00:00", updated="2026-01-02T00:05:00+00:00")
    events = [
        Event("run_done", "run_created", {}),
        Event("run_done", "approval_requested", {"step": "s2"}),
        Event("run_done", "step_edited", {"step": "s2"}),
        Event("run_done", "approval_granted", {"step": "s2"}),
        Event("run_failed", "approval_requested", {"step": "s2"}),
        Event("run_failed", "approval_rejected", {"step": "s2"}),
        Event("run_waiting", "approval_requested", {"step": "s1"}),
        Event("run_elsewhere", "approval_granted", {}),  # not in runs: ignored
    ]
    return [done, failed, waiting], events


def test_status_counts_and_rates_use_terminal_denominator(runs_and_events):
    metrics = summarise_runs(*runs_and_events)
    assert metrics["total_runs"] == 3
    assert metrics["runs_by_status"]["completed"] == 1
    assert metrics["runs_by_status"]["waiting_approval"] == 1
    assert metrics["runs_by_status"]["created"] == 0  # zero-filled
    assert metrics["terminal_runs"] == 2
    assert metrics["completion_rate"] == 0.5
    assert metrics["failure_rate"] == 0.5


def test_step_agent_and_tool_breakdowns(runs_and_events):
    metrics = summarise_runs(*runs_and_events)
    assert metrics["total_steps"] == 6
    assert metrics["avg_steps_per_run"] == 2.0
    assert metrics["steps_by_status"]["skipped"] == 1
    assert metrics["steps_by_agent"] == {"analyst": 2, "writer": 4}
    calc = metrics["tools"]["calculator"]
    assert calc == {"steps": 2, "completed": 1, "failed": 1,
                    "skipped": 0, "failure_rate": 0.5}
    save = metrics["tools"]["save_note"]
    # The waiting save_note step is neither completed nor failed, so the
    # failure-rate denominator is decided steps only (1 completed, 0 failed).
    assert save["steps"] == 3 and save["skipped"] == 1
    assert save["failure_rate"] == 0.0


def test_approval_counts_ignore_events_from_other_runs(runs_and_events):
    approvals = summarise_runs(*runs_and_events)["approvals"]
    assert approvals == {"requested": 3, "granted": 1, "rejected": 1,
                         "edited": 1, "approval_rate": 0.5}


def test_duration_stats_cover_terminal_runs_only(runs_and_events):
    duration = summarise_runs(*runs_and_events)["duration_seconds"]
    # 30s completed + 10s failed; the waiting run's 300s pause is excluded.
    assert duration == {"count": 2, "mean": 20.0, "median": 20.0,
                        "min": 10.0, "max": 30.0}


def test_waiting_run_ids_oldest_first(runs_and_events):
    runs, events = runs_and_events
    older = _run("run_older", RunStatus.WAITING_APPROVAL,
                 created="2025-12-31T00:00:00+00:00")
    metrics = summarise_runs([*runs, older], events)
    assert metrics["waiting_run_ids"] == ["run_older", "run_waiting"]


def test_empty_input_rates_are_none_not_zero():
    metrics = summarise_runs([], [])
    assert metrics["total_runs"] == 0
    assert metrics["completion_rate"] is None
    assert metrics["avg_steps_per_run"] is None
    assert metrics["approvals"]["approval_rate"] is None
    assert metrics["duration_seconds"]["mean"] is None
    assert "n/a" in render_metrics_text(metrics)


def test_unparseable_or_negative_durations_are_excluded():
    bad = _run("run_bad", RunStatus.COMPLETED, created="not-a-date")
    backwards = _run("run_back", RunStatus.FAILED,
                     created="2026-01-01T00:01:00+00:00",
                     updated="2026-01-01T00:00:00+00:00")
    duration = summarise_runs([bad, backwards], [])["duration_seconds"]
    assert duration["count"] == 0
    assert duration["median"] is None


def test_run_metrics_windows_by_creation_and_rejects_inverted_window(tmp_path):
    store = RunStore(tmp_path / "state.db")
    early = _run("run_early", RunStatus.COMPLETED,
                 created="2026-01-01T00:00:00+00:00")
    late = _run("run_late", RunStatus.FAILED,
                created="2026-02-01T00:00:00+00:00")
    store.save(early)
    store.save(late)
    store.record_event("run_early", "run_completed", {})
    store.record_event("run_late", "run_failed", {})

    windowed = run_metrics(store, since="2026-01-15T00:00:00+00:00")
    assert windowed["total_runs"] == 1
    assert windowed["failure_rate"] == 1.0
    assert windowed["events_by_kind"] == {"run_failed": 1}
    assert run_metrics(store, until="2026-01-15T00:00:00+00:00")["total_runs"] == 1
    with pytest.raises(ValueError, match="must not be after"):
        run_metrics(store, since="2026-02-01", until="2026-01-01")


def test_cli_stats_text_and_json(tmp_path, capsys):
    db = str(tmp_path / "state.db")
    assert main(["--db", db, "run", "Compute 20 + 22"]) == 0
    capsys.readouterr()

    assert main(["--db", db, "stats"]) == 0
    text = capsys.readouterr().out
    assert "Runs: 1" in text
    assert "Approvals:" in text

    assert main(["--db", db, "stats", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["total_runs"] == 1
    assert payload["tools"]["calculator"]["completed"] == 1

    # Inverted window is a clean CLI error, not a traceback.
    assert main(["--db", db, "stats", "--since", "2026-02-01",
                 "--until", "2026-01-01"]) == 1

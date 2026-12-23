"""Run metrics: aggregate observability over runs, steps, and approvals.

The audit export (:mod:`agent_orchestration.audit`) answers "what
happened, in order?"; this module answers "how is the system doing in
aggregate?" -- how many runs completed vs failed, which tools fail,
how often humans reject gated steps, and how long terminal runs took.
Everything is derived from the same SQLite store (runs + events), so
the numbers can never disagree with the audit trail they summarise.

``summarise_runs`` is the pure core (runs + events in, plain dict out)
so it is deterministic and unit-testable without a database;
``run_metrics`` is the store-backed wrapper with an optional inclusive
``created_at`` window. Rates with a zero denominator are ``None``,
never a fabricated 0.0 -- "no terminal runs yet" is not "0% success".
"""

from __future__ import annotations

import statistics
from collections import Counter
from datetime import datetime
from typing import Any

from .models import Event, Run, RunStatus, StepStatus
from .store import RunStore

_TERMINAL = (RunStatus.COMPLETED, RunStatus.FAILED)


def _rate(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def _duration_seconds(run: Run) -> float | None:
    """Wall-clock span of a run, or None if its timestamps don't parse.

    Only terminal runs are timed by the caller: a waiting run's
    ``updated_at`` says when it paused, not how long it took.
    """
    try:
        created = datetime.fromisoformat(run.created_at)
        updated = datetime.fromisoformat(run.updated_at)
    except ValueError:
        return None
    seconds = (updated - created).total_seconds()
    return seconds if seconds >= 0 else None


def summarise_runs(runs: list[Run], events: list[Event]) -> dict[str, Any]:
    """Aggregate metrics for ``runs`` and their audit ``events``.

    Events belonging to runs outside ``runs`` are ignored, so a
    time-windowed caller can pass the whole trail safely.
    """
    run_ids = {run.id for run in runs}
    own_events = [event for event in events if event.run_id in run_ids]

    runs_by_status = {status.value: 0 for status in RunStatus}
    for run in runs:
        runs_by_status[run.status.value] += 1
    terminal = sum(runs_by_status[status.value] for status in _TERMINAL)

    steps = [step for run in runs for step in run.steps]
    steps_by_status = {status.value: 0 for status in StepStatus}
    for step in steps:
        steps_by_status[step.status.value] += 1

    tools: dict[str, dict[str, Any]] = {}
    for step in steps:
        if step.tool is None:
            continue
        entry = tools.setdefault(
            step.tool, {"steps": 0, "completed": 0, "failed": 0, "skipped": 0}
        )
        entry["steps"] += 1
        if step.status is StepStatus.COMPLETED:
            entry["completed"] += 1
        elif step.status is StepStatus.FAILED:
            entry["failed"] += 1
        elif step.status is StepStatus.SKIPPED:
            entry["skipped"] += 1
    for entry in tools.values():
        decided = entry["completed"] + entry["failed"]
        entry["failure_rate"] = _rate(entry["failed"], decided)

    kinds = Counter(event.kind for event in own_events)
    granted = kinds.get("approval_granted", 0)
    rejected = kinds.get("approval_rejected", 0)

    durations = [
        seconds
        for run in runs
        if run.status in _TERMINAL
        for seconds in [_duration_seconds(run)]
        if seconds is not None
    ]

    waiting = sorted(
        (run for run in runs if run.status is RunStatus.WAITING_APPROVAL),
        key=lambda run: (run.created_at, run.id),
    )

    return {
        "total_runs": len(runs),
        "runs_by_status": runs_by_status,
        "terminal_runs": terminal,
        "completion_rate": _rate(runs_by_status[RunStatus.COMPLETED.value], terminal),
        "failure_rate": _rate(runs_by_status[RunStatus.FAILED.value], terminal),
        "total_steps": len(steps),
        "steps_by_status": steps_by_status,
        "avg_steps_per_run": (len(steps) / len(runs)) if runs else None,
        "steps_by_agent": dict(sorted(Counter(step.agent for step in steps).items())),
        "tools": dict(sorted(tools.items())),
        "approvals": {
            "requested": kinds.get("approval_requested", 0),
            "granted": granted,
            "rejected": rejected,
            "edited": kinds.get("step_edited", 0),
            "approval_rate": _rate(granted, granted + rejected),
        },
        "events_by_kind": dict(sorted(kinds.items())),
        "duration_seconds": {
            "count": len(durations),
            "mean": statistics.fmean(durations) if durations else None,
            "median": statistics.median(durations) if durations else None,
            "min": min(durations) if durations else None,
            "max": max(durations) if durations else None,
        },
        "waiting_run_ids": [run.id for run in waiting],
    }


def run_metrics(
    store: RunStore,
    *,
    since: str | None = None,
    until: str | None = None,
) -> dict[str, Any]:
    """Metrics for runs in ``store``, optionally windowed by creation time.

    ``since``/``until`` are inclusive ISO-8601 bounds on each run's
    ``created_at`` (string comparison, exact for the UTC ISO
    timestamps this system writes -- same convention as the audit
    export). An inverted window raises instead of silently matching
    nothing.
    """
    if since is not None and until is not None and since > until:
        raise ValueError(f"since ({since!r}) must not be after until ({until!r})")
    runs = store.list_runs(limit=100_000)
    if since is not None:
        runs = [run for run in runs if run.created_at >= since]
    if until is not None:
        runs = [run for run in runs if run.created_at <= until]
    return summarise_runs(runs, store.query_events())


def _fmt_rate(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1%}"


def render_metrics_text(metrics: dict[str, Any]) -> str:
    """Human-readable rendering of :func:`summarise_runs` output."""
    by_status = metrics["runs_by_status"]
    status_text = ", ".join(
        f"{name}={count}" for name, count in by_status.items() if count
    ) or "none"
    approvals = metrics["approvals"]
    duration = metrics["duration_seconds"]
    if duration["count"]:
        duration_text = (
            f"mean {duration['mean']:.2f}s, median {duration['median']:.2f}s, "
            f"max {duration['max']:.2f}s over {duration['count']} terminal run(s)"
        )
    else:
        duration_text = "n/a (no terminal runs)"
    avg_steps = metrics["avg_steps_per_run"]
    lines = [
        f"Runs: {metrics['total_runs']} ({status_text})",
        f"Completion rate: {_fmt_rate(metrics['completion_rate'])} "
        f"of {metrics['terminal_runs']} terminal run(s); "
        f"failure rate: {_fmt_rate(metrics['failure_rate'])}",
        f"Steps: {metrics['total_steps']}"
        + (f" (avg {avg_steps:.1f}/run)" if avg_steps is not None else ""),
        f"Approvals: {approvals['requested']} requested, "
        f"{approvals['granted']} granted, {approvals['rejected']} rejected, "
        f"{approvals['edited']} edited "
        f"(approval rate {_fmt_rate(approvals['approval_rate'])})",
        f"Duration: {duration_text}",
    ]
    if metrics["tools"]:
        lines.append("Tools:")
        for name, entry in metrics["tools"].items():
            lines.append(
                f"  {name}: {entry['steps']} step(s), "
                f"{entry['completed']} completed, {entry['failed']} failed, "
                f"{entry['skipped']} skipped "
                f"(failure rate {_fmt_rate(entry['failure_rate'])})"
            )
    if metrics["waiting_run_ids"]:
        lines.append(
            "Waiting for approval: " + ", ".join(metrics["waiting_run_ids"])
        )
    return "\n".join(lines)

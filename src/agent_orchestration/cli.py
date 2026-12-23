"""Command-line interface: ``agent-orch``."""

from __future__ import annotations

import argparse
import json
import sys

from .audit import export_audit_log
from .demo import run_demo
from .errors import OrchestrationError
from .metrics import render_metrics_text, run_metrics
from .models import Run
from .orchestrator import Orchestrator
from .providers import provider_from_env


def _print_run(run: Run) -> None:
    print(f"{run.id}  {run.status.value}  {run.goal}")
    for step in run.steps:
        tool = f" tool={step.tool}" if step.tool else ""
        gate = " [approval required]" if step.requires_approval else ""
        print(f"  {step.id} ({step.agent}){tool}{gate}: {step.status.value}")
        if step.output:
            for line in step.output.splitlines():
                print(f"      {line}")
        if step.error:
            print(f"      error: {step.error}")
    if run.status.value == "waiting_approval":
        print(f"Next: agent-orch approve {run.id}   (or reject / edit)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-orch",
        description="Multi-agent orchestrator with tools, persistent memory, and human approval gates.",
    )
    parser.add_argument("--db", default="agent_orchestration.db", help="SQLite state file")
    parser.add_argument(
        "--provider",
        default=None,
        help="offline (default), openai, or anthropic; keys come from the environment",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("demo", help="run the offline end-to-end demo on sample data")

    run = sub.add_parser("run", help="plan a goal and run it until it finishes or needs a human")
    run.add_argument("goal")

    for name, help_text in (
        ("status", "show a run and its steps"),
        ("events", "show a run's audit trail"),
        ("approve", "approve the waiting step and continue"),
        ("reject", "reject (skip) the waiting step and continue"),
    ):
        cmd = sub.add_parser(name, help=help_text)
        cmd.add_argument("run_id")
        if name in ("approve", "reject"):
            cmd.add_argument("--note", default="")

    edit = sub.add_parser("edit", help="edit the waiting step, then approve it")
    edit.add_argument("run_id")
    edit.add_argument("--tool-args", help="replacement tool arguments as JSON")
    edit.add_argument("--instruction")
    edit.add_argument("--note", default="")

    sub.add_parser("runs", help="list recent runs")

    stats = sub.add_parser("stats", help="aggregate run/step/tool/approval metrics")
    stats.add_argument("--since", help="only runs created at/after this ISO-8601 time")
    stats.add_argument("--until", help="only runs created at/before this ISO-8601 time")
    stats.add_argument("--json", action="store_true", help="emit metrics as JSON")

    export = sub.add_parser("export", help="export the audit trail as JSON Lines")
    export.add_argument("--run-id", help="only this run")
    export.add_argument("--status", help="only runs currently in this status")
    export.add_argument(
        "--kind",
        action="append",
        default=None,
        help="only this event kind (repeatable; 'step' includes step records)",
    )
    export.add_argument("--since", help="inclusive ISO-8601 lower bound on created_at")
    export.add_argument("--until", help="inclusive ISO-8601 upper bound on created_at")
    export.add_argument("--steps", action="store_true", help="include step records")
    export.add_argument("--limit", type=int, help="cap the number of records")
    export.add_argument("-o", "--output", help="write to this file instead of stdout")

    remember = sub.add_parser("remember", help="store a note in long-term memory")
    remember.add_argument("text")
    remember.add_argument("--tag", action="append", default=[])

    recall = sub.add_parser("recall", help="search long-term memory")
    recall.add_argument("query")
    recall.add_argument("--limit", type=int, default=3)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            print("\n".join(run_demo(args.db)))
            return 0
        orch = Orchestrator(args.db, provider=provider_from_env(args.provider))
        if args.command == "run":
            _print_run(orch.advance(orch.create_run(args.goal).id))
        elif args.command == "status":
            _print_run(orch.store.load(args.run_id))
        elif args.command == "events":
            for event in orch.store.events(args.run_id):
                print(f"{event.id:>4}  {event.created_at}  {event.kind}  {json.dumps(event.detail)}")
        elif args.command == "approve":
            _print_run(orch.approve(args.run_id, note=args.note))
        elif args.command == "reject":
            _print_run(orch.reject(args.run_id, note=args.note))
        elif args.command == "edit":
            _print_run(
                orch.edit_and_approve(
                    args.run_id,
                    tool_args=json.loads(args.tool_args) if args.tool_args else None,
                    instruction=args.instruction,
                    note=args.note,
                )
            )
        elif args.command == "export":
            count = export_audit_log(
                orch.store,
                args.output if args.output else sys.stdout,
                run_id=args.run_id,
                status=args.status,
                kinds=args.kind,
                since=args.since,
                until=args.until,
                include_steps=args.steps,
                limit=args.limit,
            )
            if args.output:
                print(f"Wrote {count} audit records to {args.output}.")
        elif args.command == "stats":
            metrics = run_metrics(orch.store, since=args.since, until=args.until)
            if args.json:
                print(json.dumps(metrics, indent=2, sort_keys=True))
            else:
                print(render_metrics_text(metrics))
        elif args.command == "runs":
            for run in orch.store.list_runs():
                print(f"{run.id}  {run.status.value:<17}  {run.goal}")
        elif args.command == "remember":
            record = orch.memory.remember(args.text, tags=tuple(args.tag))
            print(f"Stored {record.id}.")
        elif args.command == "recall":
            hits = orch.memory.search(args.query, limit=args.limit)
            if not hits:
                print("No relevant memories found.")
            for hit in hits:
                print(f"score={hit.score}  [{hit.record.id}] {hit.record.text}")
    except (OrchestrationError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

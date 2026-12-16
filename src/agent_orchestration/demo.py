"""End-to-end demo on original, invented sample data (labelled as such).

One scenario exercises the whole system: the supervisor plans, the
researcher recalls a seeded memory, the analyst runs the calculator tool,
the writer drafts a summary, the write step pauses for a human, a brand
new ``Orchestrator`` instance (a simulated process restart — state comes
from the SQLite file alone) approves and finishes it, and a final recall
shows the saved note survived.
"""

from __future__ import annotations

from pathlib import Path

from .orchestrator import Orchestrator

SAMPLE_MEMORIES = (
    "Invoice dashboard decision: the late-payment fee is 8 percent of the "
    "overdue balance, and finance reviews it monthly.",
    "Warehouse barcode scanners were replaced in March; the old units go back to the vendor.",
    "Support rota covers weekends with two people on call and a Monday handover note.",
)
DEMO_GOAL = (
    "Recall the invoice dashboard late-payment decision, compute "
    "1250 * 0.08, and save a note with the summary"
)


def run_demo(db_path: str | Path) -> list[str]:
    first = Orchestrator(db_path)
    if first.memory.count() or first.store.list_runs(limit=1):
        raise ValueError(f"{db_path} already has data; pick a fresh --db path for the demo")
    lines = ["Seeded 3 sample memories (invented demo data)."]
    for text in SAMPLE_MEMORIES:
        first.memory.remember(text, source="demo-seed")

    run = first.create_run(DEMO_GOAL)
    lines.append(f"Run {run.id}: supervisor planned {len(run.steps)} steps "
                 f"({', '.join(f'{s.id}->{s.agent}' for s in run.steps)}).")
    run = first.advance(run.id)
    for step in run.steps:
        if step.output:
            lines.append(f"  [{step.id}] {step.output.splitlines()[0]}")
    waiting = run.waiting_step()
    lines.append(
        f"Status: {run.status.value} — step {waiting.id!r} "
        f"({waiting.tool}) is waiting for a human." if waiting else f"Status: {run.status.value}"
    )

    # Simulated restart: nothing is carried over except the database file.
    second = Orchestrator(db_path)
    run = second.approve(run.id, note="demo approval")
    lines.append(f"After restart + approval: {run.status.value}.")
    save_step = run.step_by_id("save")
    lines.append(f"  [save] {save_step.output}")

    hits = second.memory.search("invoice dashboard late-payment fee summary", limit=2)
    lines.append(f"Memory now holds {second.memory.count()} notes; top recall hits:")
    lines.extend(f"  score={h.score} {h.record.text.splitlines()[0]}" for h in hits)
    events = second.store.events(run.id)
    lines.append(f"Audit trail: {len(events)} events ({', '.join(e.kind for e in events)}).")
    return lines

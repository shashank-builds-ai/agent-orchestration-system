"""Python API example: register a custom tool, run a gated goal, approve it.

Run with:  python examples/python_api.py
Uses a throwaway database in the system temp directory.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from agent_orchestration import Orchestrator, Tool

db = Path(tempfile.mkdtemp()) / "example.db"
orch = Orchestrator(db)

# Custom tools are plain callables plus a schema and an allow-list.
orch.tools.register(
    Tool(
        name="reverse_text",
        description="Reverse a string.",
        schema={
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1}},
            "required": ["text"],
            "additionalProperties": False,
        },
        func=lambda text: text[::-1],
        allowed_agents=frozenset({"analyst"}),
        timeout_seconds=2.0,
        max_retries=1,
    )
)
print("tools:", ", ".join(orch.tools.names()))

orch.memory.remember("Release checklist lives in the ops notebook, page four.")
run = orch.advance(
    orch.create_run("Recall the release checklist, compute 15 * 4, and save a note").id
)
print("before approval:", run.status.value, "| waiting on:", run.waiting_step().id)

done = Orchestrator(db).approve(run.id, note="checked by a human")  # fresh instance
print("after approval: ", done.status.value)
print("memories stored:", orch.memory.count())
print("audit events:   ", len(orch.store.events(run.id)))

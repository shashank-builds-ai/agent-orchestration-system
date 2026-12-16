"""The supervisor and the run state machine.

State machine, in full::

    created ──advance──▶ running ──step needs a human──▶ waiting_approval
                              │                                  │
                              │              approve / edit ─────┤ (step runs)
                              │              reject ─────────────┘ (step skipped)
                              ├──all steps done──▶ completed
                              └──a step raised───▶ failed

Every transition is persisted to SQLite and appended to the run's audit
trail before the next step starts, so a process can die at any point —
including while waiting for a human — and a new process can pick the run
up from the database alone. Steps run sequentially on purpose: plans here
are chains where later steps consume earlier outputs, and sequential
execution keeps the audit trail a single readable story. Independent-step
parallelism is listed as future work in the README, not implied.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from .agents import Agent, default_agents, memory_search_tool, save_note_tool
from .errors import OrchestrationError, PlanError, StateError
from .memory import MemoryStore
from .models import Run, RunStatus, Step, StepStatus, new_id
from .providers import SUPERVISOR_MARKER, OfflineProvider, Provider
from .store import RunStore
from .tools import ToolRegistry, calculator_tool, text_stats_tool

MAX_STEPS = 20
_PLACEHOLDER = re.compile(r"\{(previous_output|step:[A-Za-z0-9_-]+)\}")

SUPERVISOR_SYSTEM = f"""{SUPERVISOR_MARKER} of a small team of specialist agents.
Write a plan as JSON only, in exactly this shape:
{{"steps": [{{"id": "short-id", "agent": "agent-name", "instruction": "...",
"tool": "tool-name or omit", "tool_args": {{}}, "requires_approval": false}}]}}
Rules: use only the agents and tools listed; respect each tool's
allowed_agents; keep steps in dependency order; a tool argument may embed
{{previous_output}} or {{step:<id>}} to use an earlier step's output; set
requires_approval to true for any step that writes, sends, or deletes."""


class Orchestrator:
    def __init__(
        self,
        db_path: str | Path = "agent_orchestration.db",
        *,
        provider: Provider | None = None,
        agents: dict[str, Agent] | None = None,
        tools: ToolRegistry | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self.provider: Provider = provider or OfflineProvider()
        self.agents = agents or default_agents()
        self.store = RunStore(db_path)
        self.memory = MemoryStore(db_path)
        if tools is None:
            tools = ToolRegistry()
            for tool in (
                memory_search_tool(self.memory),
                calculator_tool(),
                text_stats_tool(),
                save_note_tool(self.memory),
            ):
                tools.register(tool)
        self.tools = tools

    # -- planning -----------------------------------------------------------

    def create_run(self, goal: str) -> Run:
        goal = goal.strip()
        if not goal:
            raise ValueError("goal must not be empty")
        run = Run(id=new_id("run"), goal=goal)
        self.store.save(run)
        self.store.record_event(run.id, "run_created", {"goal": goal, "provider": self.provider.name})
        try:
            run.steps = self._plan(goal)
        except OrchestrationError as exc:
            run.status = RunStatus.FAILED
            run.error = str(exc)
            self.store.save(run)
            self.store.record_event(run.id, "run_failed", {"stage": "planning", "error": str(exc)})
            raise
        self.store.save(run)
        self.store.record_event(
            run.id,
            "plan_created",
            {"steps": [{"id": s.id, "agent": s.agent, "tool": s.tool} for s in run.steps]},
        )
        return run

    def _plan(self, goal: str) -> list[Step]:
        user = (
            f"Goal:\n{goal}\n\n"
            f"Agents:\n{json.dumps([{'name': a.name, 'description': a.description} for a in self.agents.values()], indent=2)}\n\n"
            f"Tools:\n{json.dumps(self.tools.describe(), indent=2)}"
        )
        raw = self.provider.complete(system=SUPERVISOR_SYSTEM, user=user)
        return self._parse_plan(raw)

    def _parse_plan(self, raw: str) -> list[Step]:
        text = raw.strip()
        if text.startswith("```"):  # models love fences even when told not to
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise PlanError(f"plan was not valid JSON: {exc}") from None
        raw_steps = data.get("steps") if isinstance(data, dict) else None
        if not isinstance(raw_steps, list) or not raw_steps:
            raise PlanError("plan must be an object with a non-empty 'steps' list")
        if len(raw_steps) > MAX_STEPS:
            raise PlanError(f"plan has {len(raw_steps)} steps; the limit is {MAX_STEPS}")

        steps: list[Step] = []
        seen: set[str] = set()
        for index, item in enumerate(raw_steps):
            if not isinstance(item, dict):
                raise PlanError(f"step {index} is not an object")
            step_id = str(item.get("id") or f"step-{index + 1}")
            if step_id in seen:
                raise PlanError(f"duplicate step id {step_id!r}")
            seen.add(step_id)
            agent = item.get("agent")
            if agent not in self.agents:
                raise PlanError(f"step {step_id!r} names unknown agent {agent!r}")
            tool = item.get("tool") or None
            if tool is not None and tool not in self.tools.names():
                raise PlanError(f"step {step_id!r} names unknown tool {tool!r}")
            args = item.get("tool_args") or {}
            if not isinstance(args, dict):
                raise PlanError(f"step {step_id!r} tool_args must be an object")
            instruction = str(item.get("instruction") or "").strip()
            if not instruction:
                raise PlanError(f"step {step_id!r} has no instruction")
            steps.append(
                Step(
                    id=step_id,
                    agent=str(agent),
                    instruction=instruction,
                    tool=tool,
                    tool_args=args,
                    requires_approval=bool(item.get("requires_approval", False)),
                )
            )
        return steps

    # -- execution ----------------------------------------------------------

    def advance(self, run_id: str) -> Run:
        """Run pending steps until the run completes, fails, or needs a human."""
        run = self.store.load(run_id)
        if run.status in (RunStatus.COMPLETED, RunStatus.FAILED):
            raise StateError(f"run {run_id} is already {run.status.value}")
        if run.status is RunStatus.WAITING_APPROVAL:
            return run  # idempotent: still waiting, nothing to do
        return self._advance(run)

    def _advance(self, run: Run) -> Run:
        run.status = RunStatus.RUNNING
        self.store.save(run)
        for step in run.steps:
            if step.status is not StepStatus.PENDING:
                continue
            if step.requires_approval and not step.approved:
                step.status = StepStatus.WAITING_APPROVAL
                run.status = RunStatus.WAITING_APPROVAL
                self.store.save(run)
                self.store.record_event(
                    run.id,
                    "approval_requested",
                    {"step": step.id, "agent": step.agent, "tool": step.tool,
                     "tool_args": step.tool_args, "instruction": step.instruction},
                )
                return run
            if not self._execute_step(run, step):
                return run  # failed; state and audit trail already written
        run.status = RunStatus.COMPLETED
        self.store.save(run)
        self.store.record_event(run.id, "run_completed", {"steps": len(run.steps)})
        return run

    def _execute_step(self, run: Run, step: Step) -> bool:
        self.store.record_event(
            run.id, "step_started", {"step": step.id, "agent": step.agent, "tool": step.tool}
        )
        try:
            if step.tool:
                args = self._resolve(run, step.tool_args)
                result = self.tools.call(step.tool, args, agent=step.agent)
                step.output = _format_output(result.value)
                step.attempts = result.attempts
            else:
                step.output = self.provider.complete(
                    system=self.agents[step.agent].system_prompt,
                    user=(
                        f"Goal:\n{run.goal}\n\n"
                        f"Instruction:\n{step.instruction}\n\n"
                        f"Context from earlier steps:\n{self._context(run, before=step)}"
                    ),
                )
                step.attempts = 1
        except OrchestrationError as exc:
            step.status = StepStatus.FAILED
            step.error = str(exc)
            run.status = RunStatus.FAILED
            run.error = f"step {step.id!r}: {exc}"
            self.store.save(run)
            self.store.record_event(run.id, "step_failed", {"step": step.id, "error": str(exc)})
            self.store.record_event(run.id, "run_failed", {"step": step.id, "error": str(exc)})
            return False
        step.status = StepStatus.COMPLETED
        self.store.save(run)
        self.store.record_event(
            run.id,
            "step_completed",
            {"step": step.id, "agent": step.agent, "tool": step.tool,
             "attempts": step.attempts, "output": step.output},
        )
        return True

    @staticmethod
    def _context(run: Run, *, before: Step) -> str:
        lines = []
        for step in run.steps:
            if step is before:
                break
            if step.status is StepStatus.COMPLETED and step.output is not None:
                lines.append(f"[{step.id} via {step.agent}] {step.output}")
            elif step.status is StepStatus.SKIPPED:
                lines.append(f"[{step.id} via {step.agent}] skipped by human reviewer")
        return "\n".join(lines) if lines else "(none)"

    def _resolve(self, run: Run, value: Any) -> Any:
        """Substitute {previous_output} / {step:<id>} in tool arguments."""
        if isinstance(value, dict):
            return {k: self._resolve(run, v) for k, v in value.items()}
        if isinstance(value, list):
            return [self._resolve(run, v) for v in value]
        if not isinstance(value, str):
            return value

        def replace(match: re.Match[str]) -> str:
            token = match.group(1)
            if token == "previous_output":
                done = [s for s in run.steps if s.status is StepStatus.COMPLETED]
                if not done:
                    raise StateError("{previous_output} used before any step completed")
                return done[-1].output or ""
            step = run.step_by_id(token.removeprefix("step:"))
            if step.status is not StepStatus.COMPLETED:
                raise StateError(f"step {step.id!r} has no output to substitute")
            return step.output or ""

        return _PLACEHOLDER.sub(replace, value)

    # -- human in the loop ----------------------------------------------------

    def _waiting(self, run_id: str) -> tuple[Run, Step]:
        run = self.store.load(run_id)
        step = run.waiting_step()
        if run.status is not RunStatus.WAITING_APPROVAL or step is None:
            raise StateError(f"run {run_id} is {run.status.value}, not waiting for approval")
        return run, step

    def approve(self, run_id: str, *, note: str = "") -> Run:
        """Approve the waiting step, run it, then keep going."""
        run, step = self._waiting(run_id)
        self.store.record_event(run.id, "approval_granted", {"step": step.id, "note": note})
        step.status = StepStatus.PENDING
        step.approved = True
        run.status = RunStatus.RUNNING
        self.store.save(run)
        return self._advance(run)

    def edit_and_approve(
        self,
        run_id: str,
        *,
        tool_args: dict[str, Any] | None = None,
        instruction: str | None = None,
        note: str = "",
    ) -> Run:
        """Change the waiting step's arguments/instruction, then approve it."""
        if tool_args is None and instruction is None:
            raise ValueError("edit_and_approve needs tool_args and/or instruction")
        run, step = self._waiting(run_id)
        before = {"tool_args": step.tool_args, "instruction": step.instruction}
        if tool_args is not None:
            step.tool_args = tool_args
        if instruction is not None:
            step.instruction = instruction
        self.store.save(run)
        self.store.record_event(
            run.id,
            "step_edited",
            {"step": step.id, "before": before,
             "after": {"tool_args": step.tool_args, "instruction": step.instruction}},
        )
        return self.approve(run_id, note=note)

    def reject(self, run_id: str, *, note: str = "") -> Run:
        """Reject the waiting step (it is skipped) and continue the run."""
        run, step = self._waiting(run_id)
        step.status = StepStatus.SKIPPED
        run.status = RunStatus.RUNNING
        self.store.save(run)
        self.store.record_event(run.id, "approval_rejected", {"step": step.id, "note": note})
        return self._advance(run)


def _format_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, float):
        return f"{value:g}"
    return json.dumps(value, sort_keys=True)

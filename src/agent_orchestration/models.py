"""Core data types for runs, steps, events, and memories."""

from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


def utc_now() -> str:
    """Return the current UTC time as an ISO-8601 string."""
    return datetime.now(UTC).isoformat()


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class RunStatus(StrEnum):
    CREATED = "created"
    RUNNING = "running"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    FAILED = "failed"


class StepStatus(StrEnum):
    PENDING = "pending"
    WAITING_APPROVAL = "waiting_approval"
    COMPLETED = "completed"
    SKIPPED = "skipped"  # a human rejected this step
    FAILED = "failed"


@dataclass
class Step:
    """One unit of work the supervisor delegates to a specialist agent.

    ``tool_args`` string values may contain ``{step:<id>}`` or
    ``{previous_output}`` placeholders, resolved against earlier step
    outputs at execution time (the plan is written before results exist).
    """

    id: str
    agent: str
    instruction: str
    tool: str | None = None
    tool_args: dict[str, Any] = field(default_factory=dict)
    requires_approval: bool = False
    approved: bool = False  # a human said yes (the decision is also audited)
    status: StepStatus = StepStatus.PENDING
    output: str | None = None
    error: str | None = None
    attempts: int = 0

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["status"] = self.status.value
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Step:
        data = dict(data)
        data["status"] = StepStatus(data.get("status", "pending"))
        return cls(**data)


@dataclass
class Run:
    id: str
    goal: str
    status: RunStatus = RunStatus.CREATED
    steps: list[Step] = field(default_factory=list)
    created_at: str = field(default_factory=utc_now)
    updated_at: str = field(default_factory=utc_now)
    error: str | None = None

    def step_by_id(self, step_id: str) -> Step:
        for step in self.steps:
            if step.id == step_id:
                return step
        raise KeyError(f"no step {step_id!r} in run {self.id}")

    def waiting_step(self) -> Step | None:
        for step in self.steps:
            if step.status is StepStatus.WAITING_APPROVAL:
                return step
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "goal": self.goal,
            "status": self.status.value,
            "steps": [s.to_dict() for s in self.steps],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "error": self.error,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Run:
        return cls(
            id=data["id"],
            goal=data["goal"],
            status=RunStatus(data["status"]),
            steps=[Step.from_dict(s) for s in data.get("steps", [])],
            created_at=data["created_at"],
            updated_at=data["updated_at"],
            error=data.get("error"),
        )


@dataclass(frozen=True)
class Event:
    """One entry in a run's append-only audit trail."""

    run_id: str
    kind: str
    detail: dict[str, Any]
    created_at: str = field(default_factory=utc_now)
    id: int | None = None


@dataclass(frozen=True)
class MemoryRecord:
    id: str
    text: str
    tags: tuple[str, ...] = ()
    source: str = "manual"
    created_at: str = field(default_factory=utc_now)


@dataclass(frozen=True)
class MemoryHit:
    record: MemoryRecord
    score: float

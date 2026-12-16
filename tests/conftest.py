from __future__ import annotations

import json
from typing import Any

import pytest

from agent_orchestration import Orchestrator
from agent_orchestration.providers import SUPERVISOR_MARKER


class ScriptedProvider:
    """Returns a fixed plan (or raw text) and fixed prose; records prompts."""

    name = "scripted"

    def __init__(self, plan: Any, prose: str = "drafted text") -> None:
        self.plan = plan
        self.prose = prose
        self.prompts: list[tuple[str, str]] = []

    def complete(self, *, system: str, user: str) -> str:
        self.prompts.append((system, user))
        if SUPERVISOR_MARKER in system:
            return self.plan if isinstance(self.plan, str) else json.dumps(self.plan)
        return self.prose


@pytest.fixture
def db(tmp_path):
    return tmp_path / "state.db"


@pytest.fixture
def orch(db):
    return Orchestrator(db)

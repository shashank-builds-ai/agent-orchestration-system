"""A small multi-agent orchestrator: supervisor, tools, memory, human gates."""

from .agents import Agent, default_agents
from .audit import audit_jsonl, audit_records, export_audit_log
from .errors import (
    OrchestrationError,
    PlanError,
    ProviderError,
    StateError,
    ToolError,
)
from .memory import MemoryStore
from .metrics import render_metrics_text, run_metrics, summarise_runs
from .models import Event, MemoryHit, MemoryRecord, Run, RunStatus, Step, StepStatus
from .orchestrator import Orchestrator
from .providers import AnthropicProvider, OfflineProvider, OpenAIProvider, Provider
from .tools import Tool, ToolRegistry

__all__ = [
    "Agent",
    "AnthropicProvider",
    "Event",
    "MemoryHit",
    "MemoryRecord",
    "MemoryStore",
    "OfflineProvider",
    "OpenAIProvider",
    "OrchestrationError",
    "Orchestrator",
    "PlanError",
    "Provider",
    "ProviderError",
    "Run",
    "RunStatus",
    "StateError",
    "Step",
    "StepStatus",
    "Tool",
    "ToolError",
    "ToolRegistry",
    "audit_jsonl",
    "audit_records",
    "default_agents",
    "export_audit_log",
    "render_metrics_text",
    "run_metrics",
    "summarise_runs",
]

__version__ = "0.1.0"

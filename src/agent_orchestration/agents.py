"""Specialist agents and the memory-backed tools they are allowed to use."""

from __future__ import annotations

from dataclasses import dataclass

from .memory import MemoryStore
from .tools import Tool


@dataclass(frozen=True)
class Agent:
    name: str
    description: str
    system_prompt: str


def default_agents() -> dict[str, Agent]:
    agents = [
        Agent(
            name="researcher",
            description="Recalls relevant stored context before anyone acts.",
            system_prompt=(
                "You are the researcher. Report only context you were given or "
                "retrieved; say plainly when nothing relevant is stored."
            ),
        ),
        Agent(
            name="analyst",
            description="Does arithmetic and measurement with tools, not by guessing.",
            system_prompt=(
                "You are the analyst. Use tools for every number and show the "
                "inputs behind each result."
            ),
        ),
        Agent(
            name="writer",
            description="Turns earlier step outputs into a short summary and saves notes.",
            system_prompt=(
                "You are the writer. Summarise only what earlier steps produced; "
                "do not add facts of your own."
            ),
        ),
    ]
    return {a.name: a for a in agents}


def memory_search_tool(memory: MemoryStore) -> Tool:
    def memory_search(query: str, limit: int = 3) -> str:
        hits = memory.search(query, limit=limit)
        if not hits:
            return "No relevant memories found."
        return "\n".join(f"[{h.record.id} score={h.score}] {h.record.text}" for h in hits)

    return Tool(
        name="memory_search",
        description="Search long-term memory for notes relevant to a query.",
        schema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "minLength": 1},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
        func=memory_search,
        allowed_agents=frozenset({"researcher"}),
    )


def save_note_tool(memory: MemoryStore) -> Tool:
    def save_note(text: str) -> str:
        record = memory.remember(text, source="agent")
        return f"Saved memory {record.id}."

    return Tool(
        name="save_note",
        description="Write a note to long-term memory. A write, so plans gate it.",
        schema={
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1}},
            "required": ["text"],
            "additionalProperties": False,
        },
        func=save_note,
        allowed_agents=frozenset({"writer"}),
    )

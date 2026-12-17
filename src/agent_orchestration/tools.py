"""Tool registry: schema validation, allow-lists, timeouts, and retries.

Tools are plain Python callables registered with a small JSON-Schema-like
description of their arguments. Only the subset of JSON Schema this
project needs is implemented (object properties, required keys, primitive
types, enums, string/number bounds, and closed objects) — deliberately,
so the runtime stays dependency-free and every validation rule is tested
here rather than assumed from a library.
"""

from __future__ import annotations

import ast
import math
import operator
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Any

from .errors import (
    ToolExecutionError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
    UnknownToolError,
)

_TYPE_CHECKS: dict[str, Callable[[Any], bool]] = {
    "string": lambda v: isinstance(v, str),
    # bool is a subclass of int in Python; keep them distinct here.
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "array": lambda v: isinstance(v, list),
    "object": lambda v: isinstance(v, dict),
}


def validate_args(schema: dict[str, Any], args: dict[str, Any]) -> None:
    """Raise :class:`ToolValidationError` if ``args`` breaks ``schema``."""
    if not isinstance(args, dict):
        raise ToolValidationError("tool arguments must be an object")
    properties: dict[str, Any] = schema.get("properties", {})
    for key in schema.get("required", []):
        if key not in args:
            raise ToolValidationError(f"missing required argument {key!r}")
    if schema.get("additionalProperties") is False:
        unknown = sorted(set(args) - set(properties))
        if unknown:
            raise ToolValidationError(f"unknown argument(s): {', '.join(unknown)}")
    for key, value in args.items():
        spec = properties.get(key)
        if spec is None:
            continue
        expected = spec.get("type")
        if expected is not None:
            check = _TYPE_CHECKS.get(expected)
            if check is None:
                raise ToolValidationError(f"schema for {key!r} uses unsupported type {expected!r}")
            if not check(value):
                raise ToolValidationError(
                    f"argument {key!r} must be {expected}, got {type(value).__name__}"
                )
        if "enum" in spec and value not in spec["enum"]:
            raise ToolValidationError(f"argument {key!r} must be one of {spec['enum']}")
        if isinstance(value, str):
            if len(value) < spec.get("minLength", 0):
                raise ToolValidationError(f"argument {key!r} is shorter than minLength")
            if "maxLength" in spec and len(value) > spec["maxLength"]:
                raise ToolValidationError(f"argument {key!r} is longer than maxLength")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if "minimum" in spec and value < spec["minimum"]:
                raise ToolValidationError(f"argument {key!r} is below minimum {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]:
                raise ToolValidationError(f"argument {key!r} is above maximum {spec['maximum']}")


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    schema: dict[str, Any]
    func: Callable[..., Any]
    # Agents allowed to call this tool. Empty means "any registered agent".
    allowed_agents: frozenset[str] = frozenset()
    timeout_seconds: float = 5.0
    max_retries: int = 0  # extra attempts after the first failure
    retry_backoff_seconds: float = 0.1


@dataclass(frozen=True)
class ToolResult:
    value: Any
    attempts: int


@dataclass
class ToolRegistry:
    _tools: dict[str, Tool] = field(default_factory=dict)
    # Injectable so tests can assert backoff without actually sleeping.
    sleep: Callable[[float], None] = time.sleep

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool {tool.name!r} is already registered")
        # NaN slips past plain comparisons (nan <= 0 is False) and would
        # only blow up later inside future.result()/sleep(), so reject
        # non-finite timing values at registration time.
        if not math.isfinite(tool.timeout_seconds) or tool.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if tool.max_retries < 0:
            raise ValueError("max_retries cannot be negative")
        if not math.isfinite(tool.retry_backoff_seconds) or tool.retry_backoff_seconds < 0:
            raise ValueError("retry_backoff_seconds cannot be negative")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool:
        try:
            return self._tools[name]
        except KeyError:
            raise UnknownToolError(f"no tool named {name!r}") from None

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> list[dict[str, Any]]:
        """Catalogue handed to the supervisor when it writes a plan."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "schema": t.schema,
                "allowed_agents": sorted(t.allowed_agents),
            }
            for t in (self._tools[n] for n in self.names())
        ]

    def call(self, name: str, args: dict[str, Any], *, agent: str) -> ToolResult:
        """Validate, authorise, and run a tool with timeout and retries.

        Validation and permission failures are never retried — repeating a
        malformed or forbidden call cannot make it succeed. Timeouts are
        not retried either: the worker thread cannot be killed in Python,
        so a retry would pile a second runaway thread on the first.
        """
        tool = self.get(name)
        if tool.allowed_agents and agent not in tool.allowed_agents:
            raise ToolPermissionError(
                f"agent {agent!r} may not call {name!r} "
                f"(allowed: {', '.join(sorted(tool.allowed_agents))})"
            )
        validate_args(tool.schema, args)

        last_error: Exception | None = None
        for attempt in range(1, tool.max_retries + 2):
            try:
                return ToolResult(value=self._run_once(tool, args), attempts=attempt)
            except ToolTimeoutError:
                raise
            except Exception as exc:  # tool code failed; maybe transient
                last_error = exc
                if attempt <= tool.max_retries:
                    self.sleep(tool.retry_backoff_seconds * (2 ** (attempt - 1)))
        raise ToolExecutionError(
            f"tool {name!r} failed after {tool.max_retries + 1} attempt(s): {last_error}"
        ) from last_error

    @staticmethod
    def _run_once(tool: Tool, args: dict[str, Any]) -> Any:
        executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=f"tool-{tool.name}")
        try:
            future = executor.submit(tool.func, **args)
            return future.result(timeout=tool.timeout_seconds)
        except FutureTimeout:
            raise ToolTimeoutError(
                f"tool {tool.name!r} exceeded its {tool.timeout_seconds}s timeout"
            ) from None
        finally:
            # Never block shutdown on a stuck tool thread.
            executor.shutdown(wait=False, cancel_futures=True)


# ---------------------------------------------------------------------------
# Built-in tools
# ---------------------------------------------------------------------------

_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


def _eval_node(node: ast.expr) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 64:
            raise ValueError("exponent too large")
        return _OPERATORS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    raise ValueError(f"unsupported expression element: {type(node).__name__}")


def calculator(expression: str) -> float:
    """Evaluate arithmetic by walking an AST allow-list — never ``eval``."""
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


def text_stats(text: str) -> dict[str, Any]:
    words = re.findall(r"[A-Za-z0-9']+", text)
    sentences = [s for s in re.split(r"[.!?]+", text) if s.strip()]
    return {
        "words": len(words),
        "sentences": len(sentences),
        "characters": len(text),
        "average_word_length": round(sum(len(w) for w in words) / len(words), 2) if words else 0.0,
    }


def calculator_tool() -> Tool:
    return Tool(
        name="calculator",
        description="Evaluate an arithmetic expression such as '1250 * 0.08'.",
        schema={
            "type": "object",
            "properties": {"expression": {"type": "string", "minLength": 1, "maxLength": 200}},
            "required": ["expression"],
            "additionalProperties": False,
        },
        func=calculator,
        allowed_agents=frozenset({"analyst"}),
    )


def text_stats_tool() -> Tool:
    return Tool(
        name="text_stats",
        description="Count words, sentences, and characters in a piece of text.",
        schema={
            "type": "object",
            "properties": {"text": {"type": "string", "minLength": 1}},
            "required": ["text"],
            "additionalProperties": False,
        },
        func=text_stats,
        allowed_agents=frozenset({"analyst", "researcher"}),
    )

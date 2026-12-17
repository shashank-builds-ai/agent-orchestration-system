import math
import time

import pytest

from agent_orchestration.errors import (
    ToolExecutionError,
    ToolPermissionError,
    ToolTimeoutError,
    ToolValidationError,
    UnknownToolError,
)
from agent_orchestration.tools import Tool, ToolRegistry, calculator, calculator_tool, text_stats


def registry_with(tool):
    registry = ToolRegistry()
    registry.register(tool)
    return registry


def echo_tool(**overrides):
    defaults = dict(
        name="echo",
        description="echo",
        schema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "minLength": 1, "maxLength": 5},
                "times": {"type": "integer", "minimum": 1, "maximum": 3},
                "mode": {"type": "string", "enum": ["plain", "loud"]},
            },
            "required": ["text"],
            "additionalProperties": False,
        },
        func=lambda text, times=1, mode="plain": text * times,
    )
    return Tool(**{**defaults, **overrides})


def test_calculator_arithmetic_and_precedence():
    assert calculator("1250 * 0.08") == 100.0
    assert calculator("(2 + 3) * 4 - 1") == 19.0
    assert calculator("-2 ** 3") == -8.0


@pytest.mark.parametrize(
    "expression",
    ["__import__('os').system('x')", "open('f')", "x + 1", "2 ** 999", "[1,2][0]", "'a'*3"],
)
def test_calculator_rejects_anything_but_arithmetic(expression):
    with pytest.raises((ValueError, SyntaxError)):
        calculator(expression)


def test_text_stats():
    assert text_stats("One two. Three!") == {
        "words": 3,
        "sentences": 2,
        "characters": 15,
        "average_word_length": 3.67,
    }
    assert text_stats("")["average_word_length"] == 0.0


def test_allow_list_is_enforced():
    registry = registry_with(calculator_tool())
    assert registry.call("calculator", {"expression": "1+1"}, agent="analyst").value == 2.0
    with pytest.raises(ToolPermissionError, match="may not call"):
        registry.call("calculator", {"expression": "1+1"}, agent="writer")


def test_unknown_tool_and_duplicate_registration():
    registry = registry_with(echo_tool())
    with pytest.raises(UnknownToolError):
        registry.call("nope", {}, agent="analyst")
    with pytest.raises(ValueError, match="already registered"):
        registry.register(echo_tool())


def test_registration_rejects_invalid_timing_configuration():
    # NaN/inf timeouts and negative backoff used to register cleanly and
    # only fail later, mid-call, inside future.result() or sleep().
    for overrides in (
        {"timeout_seconds": 0},
        {"timeout_seconds": -1},
        {"timeout_seconds": math.inf},
        {"timeout_seconds": math.nan},
        {"max_retries": -1},
        {"retry_backoff_seconds": -0.1},
        {"retry_backoff_seconds": math.inf},
        {"retry_backoff_seconds": math.nan},
    ):
        with pytest.raises(ValueError):
            ToolRegistry().register(echo_tool(**overrides))
    # Zero backoff (retry immediately) stays valid.
    ToolRegistry().register(echo_tool(retry_backoff_seconds=0))


@pytest.mark.parametrize(
    "args, message",
    [
        ({}, "missing required"),
        ({"text": 3}, "must be string"),
        ({"text": "hi", "extra": 1}, "unknown argument"),
        ({"text": ""}, "minLength"),
        ({"text": "too-long"}, "maxLength"),
        ({"text": "hi", "times": 9}, "above maximum"),
        ({"text": "hi", "times": 0}, "below minimum"),
        ({"text": "hi", "times": True}, "must be integer"),
        ({"text": "hi", "mode": "quiet"}, "must be one of"),
    ],
)
def test_schema_validation(args, message):
    registry = registry_with(echo_tool())
    with pytest.raises(ToolValidationError, match=message):
        registry.call("echo", args, agent="anyone")


def test_validation_failure_is_not_retried():
    calls = []
    registry = registry_with(echo_tool(max_retries=3, func=lambda **kw: calls.append(kw)))
    with pytest.raises(ToolValidationError):
        registry.call("echo", {}, agent="anyone")
    assert calls == []


def test_retries_with_exponential_backoff_then_success():
    attempts = {"n": 0}
    sleeps = []

    def flaky(text):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise RuntimeError("transient")
        return text.upper()

    registry = ToolRegistry(sleep=sleeps.append)
    registry.register(echo_tool(func=flaky, max_retries=2, retry_backoff_seconds=0.5))
    result = registry.call("echo", {"text": "ok"}, agent="anyone")
    assert (result.value, result.attempts) == ("OK", 3)
    assert sleeps == [0.5, 1.0]


def test_retries_exhausted_raises_execution_error():
    def always_fails(text):
        raise RuntimeError("down")

    registry = ToolRegistry(sleep=lambda _: None)
    registry.register(echo_tool(func=always_fails, max_retries=1))
    with pytest.raises(ToolExecutionError, match="after 2 attempt"):
        registry.call("echo", {"text": "ok"}, agent="anyone")


def test_timeout():
    registry = registry_with(
        echo_tool(func=lambda text: time.sleep(2), timeout_seconds=0.05, max_retries=3)
    )
    started = time.monotonic()
    with pytest.raises(ToolTimeoutError):
        registry.call("echo", {"text": "ok"}, agent="anyone")
    assert time.monotonic() - started < 1.0  # timed out once, not retried

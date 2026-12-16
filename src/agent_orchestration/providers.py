"""Model providers: one deterministic offline default, two optional adapters.

The default provider is rule-based and labelled as such. It is not a
language model and does not pretend to be one — it exists so the whole
system (planning, delegation, tools, approval gates, memory, audit trail)
can be run and tested with no key, no network, and identical output every
time. The OpenAI and Anthropic adapters speak to the real HTTP APIs using
only the standard library; keys come from the environment, and their tests
inject a fake transport, so no test ever makes a network call.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any, Protocol

from .errors import ProviderError

# (url, headers, JSON payload) -> parsed JSON response
Transport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]

SUPERVISOR_MARKER = "You are the supervisor"


class Provider(Protocol):
    name: str

    def complete(self, *, system: str, user: str) -> str: ...


def _section(text: str, heading: str) -> str:
    """Return the text under ``heading:`` up to the next blank-line heading."""
    match = re.search(rf"^{re.escape(heading)}:\n(.*?)(?=\n\n[A-Z][^\n]*:\n|\Z)", text, re.S | re.M)
    return match.group(1).strip() if match else ""


_ARITHMETIC = re.compile(r"-?\d+(?:\.\d+)?(?:\s*[-+*/%]\s*-?\d+(?:\.\d+)?)+")
_WRITE_INTENT = re.compile(r"\b(save|record|remember|note|publish|send|store)\b", re.I)


class OfflineProvider:
    """Deterministic, rule-based stand-in for a language model.

    Planning rules, stated plainly: always recall relevant memory first;
    run the calculator if the goal contains an arithmetic expression,
    otherwise measure the goal text; draft a summary from what the earlier
    steps actually produced; and if the goal asks to save/send/record
    something, add a final write step that requires human approval.
    """

    name = "offline"

    def complete(self, *, system: str, user: str) -> str:
        if SUPERVISOR_MARKER in system:
            return json.dumps({"steps": self._plan(_section(user, "Goal"))})
        return self._draft(user)

    @staticmethod
    def _plan(goal: str) -> list[dict[str, Any]]:
        steps: list[dict[str, Any]] = [
            {
                "id": "recall",
                "agent": "researcher",
                "instruction": "Find stored context relevant to the goal.",
                "tool": "memory_search",
                "tool_args": {"query": goal, "limit": 3},
            }
        ]
        expression = _ARITHMETIC.search(goal)
        if expression:
            steps.append(
                {
                    "id": "compute",
                    "agent": "analyst",
                    "instruction": f"Evaluate {expression.group(0).strip()}.",
                    "tool": "calculator",
                    "tool_args": {"expression": expression.group(0).strip()},
                }
            )
        else:
            steps.append(
                {
                    "id": "measure",
                    "agent": "analyst",
                    "instruction": "Measure the goal text.",
                    "tool": "text_stats",
                    "tool_args": {"text": goal},
                }
            )
        steps.append(
            {
                "id": "draft",
                "agent": "writer",
                "instruction": "Summarise the recalled context and the analysis.",
            }
        )
        if _WRITE_INTENT.search(goal):
            steps.append(
                {
                    "id": "save",
                    "agent": "writer",
                    "instruction": "Save the summary to long-term memory.",
                    "tool": "save_note",
                    "tool_args": {"text": "{previous_output}"},
                    "requires_approval": True,
                }
            )
        return steps

    @staticmethod
    def _draft(user: str) -> str:
        goal = _section(user, "Goal")
        context = _section(user, "Context from earlier steps")
        lines = [f"Summary for: {goal}"] if goal else ["Summary"]
        if context and context != "(none)":
            lines.extend(f"- {line}" for line in context.splitlines() if line.strip())
        else:
            lines.append("- No earlier step produced context.")
        return "\n".join(lines)


def http_transport(timeout_seconds: float = 60.0) -> Transport:
    """Real transport: POST JSON with urllib, surface failures without keys."""

    def send(url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={**headers, "Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
                return dict(json.loads(response.read().decode()))
        except urllib.error.HTTPError as exc:
            raise ProviderError(f"{url} returned HTTP {exc.code}") from None
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            raise ProviderError(f"request to {url} failed: {exc}") from None

    return send


def _require(value: str | None, env_name: str) -> str:
    resolved = value or os.environ.get(env_name)
    if not resolved:
        raise ProviderError(f"set {env_name} in the environment (never commit it)")
    return resolved


class OpenAIProvider:
    """Adapter for the OpenAI chat-completions API. Optional; off by default."""

    name = "openai"
    url = "https://api.openai.com/v1/chat/completions"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        transport: Transport | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self._api_key = _require(api_key, "OPENAI_API_KEY")
        # No hard-coded model name: model catalogues change faster than repos.
        self.model = _require(model, "OPENAI_MODEL")
        self._transport = transport or http_transport()
        self.max_tokens = max_tokens

    def complete(self, *, system: str, user: str) -> str:
        response = self._transport(
            self.url,
            {"Authorization": f"Bearer {self._api_key}"},
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        try:
            return str(response["choices"][0]["message"]["content"])
        except (KeyError, IndexError, TypeError):
            raise ProviderError("OpenAI response had no message content") from None


class AnthropicProvider:
    """Adapter for the Anthropic messages API. Optional; off by default."""

    name = "anthropic"
    url = "https://api.anthropic.com/v1/messages"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        transport: Transport | None = None,
        max_tokens: int = 1024,
    ) -> None:
        self._api_key = _require(api_key, "ANTHROPIC_API_KEY")
        self.model = _require(model, "ANTHROPIC_MODEL")
        self._transport = transport or http_transport()
        self.max_tokens = max_tokens

    def complete(self, *, system: str, user: str) -> str:
        response = self._transport(
            self.url,
            {"x-api-key": self._api_key, "anthropic-version": "2023-06-01"},
            {
                "model": self.model,
                "max_tokens": self.max_tokens,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
        )
        try:
            blocks = response["content"]
            text = "".join(b["text"] for b in blocks if b.get("type") == "text")
        except (KeyError, TypeError):
            raise ProviderError("Anthropic response had no text content") from None
        if not text:
            raise ProviderError("Anthropic response had no text content")
        return text


def provider_from_env(name: str | None = None) -> Provider:
    """Pick a provider by name, defaulting to ``AGENT_ORCH_PROVIDER``/offline."""
    chosen = (name or os.environ.get("AGENT_ORCH_PROVIDER") or "offline").lower()
    if chosen == "offline":
        return OfflineProvider()
    if chosen == "openai":
        return OpenAIProvider()
    if chosen == "anthropic":
        return AnthropicProvider()
    raise ProviderError(f"unknown provider {chosen!r} (offline, openai, or anthropic)")

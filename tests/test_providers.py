"""Adapters are tested against a fake transport — never the network."""

import json

import pytest

from agent_orchestration.errors import ProviderError
from agent_orchestration.orchestrator import SUPERVISOR_SYSTEM
from agent_orchestration.providers import (
    AnthropicProvider,
    OfflineProvider,
    OpenAIProvider,
    provider_from_env,
)


def plan_for(goal):
    raw = OfflineProvider().complete(
        system=SUPERVISOR_SYSTEM, user=f"Goal:\n{goal}\n\nAgents:\n[]\n\nTools:\n[]"
    )
    return json.loads(raw)["steps"]


def test_offline_plan_is_deterministic_and_gates_writes():
    goal = "Recall the fee decision, compute 1250 * 0.08, and save a note"
    assert plan_for(goal) == plan_for(goal)
    steps = plan_for(goal)
    assert [s["id"] for s in steps] == ["recall", "compute", "draft", "save"]
    assert steps[1]["tool_args"] == {"expression": "1250 * 0.08"}
    assert steps[3]["requires_approval"] is True


def test_offline_plan_without_arithmetic_or_write_intent():
    steps = plan_for("What do we know about the support rota?")
    assert [s["id"] for s in steps] == ["recall", "measure", "draft"]
    assert not any(s.get("requires_approval") for s in steps)


def test_openai_adapter_request_and_response():
    seen = {}

    def transport(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        return {"choices": [{"message": {"content": "hello"}}]}

    provider = OpenAIProvider(api_key="test-key", model="test-model", transport=transport)
    assert provider.complete(system="s", user="u") == "hello"
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["headers"]["Authorization"] == "Bearer test-key"
    assert seen["payload"]["model"] == "test-model"
    assert seen["payload"]["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]


def test_anthropic_adapter_joins_text_blocks():
    seen = {}

    def transport(url, headers, payload):
        seen.update(url=url, headers=headers, payload=payload)
        return {"content": [{"type": "text", "text": "hel"}, {"type": "text", "text": "lo"}]}

    provider = AnthropicProvider(api_key="test-key", model="test-model", transport=transport)
    assert provider.complete(system="s", user="u") == "hello"
    assert seen["headers"]["x-api-key"] == "test-key"
    assert seen["payload"]["system"] == "s"


@pytest.mark.parametrize(
    "make",
    [
        lambda t: OpenAIProvider(api_key="k", model="m", transport=t),
        lambda t: AnthropicProvider(api_key="k", model="m", transport=t),
    ],
)
def test_malformed_adapter_response_is_a_provider_error(make):
    provider = make(lambda *args: {"unexpected": True})
    with pytest.raises(ProviderError):
        provider.complete(system="s", user="u")


def test_keys_and_models_come_from_the_environment(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        OpenAIProvider(model="m")
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    assert OpenAIProvider(transport=lambda *a: {}).model == "env-model"


def test_provider_from_env_defaults_offline(monkeypatch):
    monkeypatch.delenv("AGENT_ORCH_PROVIDER", raising=False)
    assert isinstance(provider_from_env(), OfflineProvider)
    with pytest.raises(ProviderError, match="unknown provider"):
        provider_from_env("carrier-pigeon")

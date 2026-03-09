"""Tests for config loading."""

from smagentic.config.loader import load_workflow
from smagentic.providers.anthropic import AnthropicProvider

YAML_LIKE = {
    "name": "test_wf",
    "initial_state": "implement",
    "states": {
        "implement": {
            "transitions": ["done"],
            "agent": {
                "provider": {"type": "anthropic", "model": "claude-haiku-4-5-20251001"},
                "system_prompt": "Do the work then transition.",
            },
        },
        "done": {"terminal": True},
    },
}

YAML_NAMED_PROVIDER = {
    "name": "test_named",
    "initial_state": "work",
    "providers": {
        "anthropic:fast": {"model": "claude-haiku-4-5-20251001"},
    },
    "states": {
        "work": {
            "transitions": ["done"],
            "agent": {
                "provider": "fast",
                "system_prompt": "Do the work.",
            },
        },
        "done": {"terminal": True},
    },
}


def test_load_workflow_from_dict():
    wf = load_workflow(YAML_LIKE)
    assert wf.name == "test_wf"
    assert wf.initial_state == "implement"
    assert "done" in wf.states
    assert wf.states["done"].terminal is True
    agent = wf.states["implement"].agent
    assert agent is not None
    assert isinstance(agent.provider, AnthropicProvider)
    assert agent.provider.model == "claude-haiku-4-5-20251001"


def test_load_workflow_named_provider():
    wf = load_workflow(YAML_NAMED_PROVIDER)
    agent = wf.states["work"].agent
    assert agent is not None
    assert isinstance(agent.provider, AnthropicProvider)
    assert agent.provider.model == "claude-haiku-4-5-20251001"
    assert agent.provider.name == "fast"

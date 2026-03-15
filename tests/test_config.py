"""Tests for config loading."""

from smagentic.config.loader import load_workflow
from smagentic.fsm import StateMachineWorkflow, AgentState, TerminalState
from smagentic.providers.anthropic import AnthropicProvider

YAML_LIKE = {
    "name": "test_wf",
    "initial_state": "implement",
    "states": {
        "implement": {
            "type": "agent",
            "transitions": ["done"],
            "agent_config": {
                "provider": {"type": "anthropic", "model": "claude-haiku-4-5-20251001"},
                "system_prompt": "Do the work then transition.",
            },
        },
        "done": {"type": "terminal"},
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
            "type": "agent",
            "transitions": ["done"],
            "agent_config": {
                "provider": "fast",
                "system_prompt": "Do the work.",
            },
        },
        "done": {"type": "terminal"},
    },
}


def test_load_workflow_from_dict():
    wf = load_workflow(YAML_LIKE)
    assert isinstance(wf, StateMachineWorkflow)
    assert isinstance(wf.states["implement"], AgentState)
    assert isinstance(wf.states["done"], TerminalState)
    assert wf.initial_state == "implement"
    agent_state = wf.states["implement"]
    assert isinstance(agent_state, AgentState)
    assert isinstance(agent_state.agent_config.provider, AnthropicProvider)
    assert agent_state.agent_config.provider.model == "claude-haiku-4-5-20251001"


def test_load_workflow_named_provider():
    wf = load_workflow(YAML_NAMED_PROVIDER)
    assert isinstance(wf, StateMachineWorkflow)
    agent_state = wf.states["work"]
    assert isinstance(agent_state, AgentState)
    assert isinstance(agent_state.agent_config.provider, AnthropicProvider)
    assert agent_state.agent_config.provider.model == "claude-haiku-4-5-20251001"

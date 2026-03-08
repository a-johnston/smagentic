"""Tests for config loading."""

from smagentic.config.loader import load_workflow

YAML_LIKE = {
    "name": "test_wf",
    "initial_state": "implement",
    "states": {
        "implement": {
            "transitions": ["done"],
            "agent": {
                "provider": "anthropic",
                "model": "claude-haiku-4-5-20251001",
                "system_prompt": "Do the work then transition.",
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
    assert wf.states["implement"].agent is not None
    assert wf.states["implement"].agent.model == "claude-haiku-4-5-20251001"

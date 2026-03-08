"""Tests for workflow definition and validation."""

import pytest

from smagentic.workflow import State, Workflow


def test_workflow_validates_initial_state():
    with pytest.raises(ValueError, match="initial_state"):
        Workflow(name="test", states={"a": State(terminal=True)}, initial_state="missing")


def test_workflow_validates_transitions():
    with pytest.raises(ValueError, match="unknown state"):
        Workflow(
            name="test",
            states={"a": State(transitions=["b"])},
            initial_state="a",
        )


def test_terminal_inferred_from_empty_transitions():
    state = State(transitions=[])
    assert state.terminal is True


def test_valid_workflow():
    wf = Workflow(
        name="test",
        states={
            "a": State(transitions=["b"]),
            "b": State(terminal=True),
        },
        initial_state="a",
    )
    assert wf.initial_state == "a"
    assert wf.get_state("b").terminal is True

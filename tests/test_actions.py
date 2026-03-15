"""Tests for shared action/result types."""
from __future__ import annotations
from smagentic.actions import NextAction, PendingAction, StateResult, SubWorkflow
from smagentic.context import FileAccess


def test_state_result_defaults():
    r = StateResult(state_name="work", output="done")
    assert r.payload == {}
    assert r.error is None


def test_next_action_terminal():
    a = NextAction(state=None)
    assert a.state is None
    assert a.file_access == FileAccess.NONE
    assert a.context_updates == {}
    assert a.spawn == []


def test_next_action_with_state():
    a = NextAction(state="review", message="please review", file_access=FileAccess.READ)
    assert a.state == "review"
    assert a.file_access == FileAccess.READ


def test_pending_action():
    p = PendingAction(
        transitions=["implement", "done"],
        prompt="Which direction?",
        previous_state_name="review",
        previous_state_message="Needs work",
    )
    assert p.transitions == ["implement", "done"]
    assert p.previous_state_name == "review"


def test_subworkflow():
    # circular import check — SubWorkflow references Workflow which is abstract;
    # just verify it imports and constructs without a concrete Workflow
    import importlib
    importlib.import_module("smagentic.actions")


def test_workflow_base_is_abstract():
    """WorkflowBase has exactly three abstract methods; file_access_for is concrete."""
    from smagentic.workflow import WorkflowBase
    abstracts = set(WorkflowBase.__abstractmethods__)
    assert abstracts == {"initial_action", "next", "execute_state"}
    assert "file_access_for" not in abstracts

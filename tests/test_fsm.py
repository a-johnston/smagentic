"""Tests for FSM state types and StateMachineWorkflow."""
from __future__ import annotations

import pytest

from smagentic.fsm import TerminalState, UserState
from smagentic.fsm import MethodState
from smagentic.queue import StateTask
from smagentic.context import FileAccess, TaskContext, _set_context
from pathlib import Path


def test_terminal_state_constructs():
    t = TerminalState()
    assert t is not None


def test_terminal_state_has_no_execute():
    t = TerminalState()
    assert not hasattr(t, "execute")


def test_user_state_fields():
    u = UserState(transitions=["implement", "done"], prompt="What next?")
    assert u.transitions == ["implement", "done"]
    assert u.prompt == "What next?"
    assert u.file_access.value == "none"


def test_user_state_prompt_defaults_empty():
    u = UserState(transitions=["a"])
    assert u.prompt == ""


def _make_task(tmp_path: Path) -> StateTask:
    return StateTask.new(
        workflow_name="test",
        state_name="mstate",
        message="go",
    )


@pytest.mark.asyncio
async def test_method_state_success(tmp_path):
    """MethodState.execute() calls fn() and returns a StateResult."""
    from smagentic.actions import StateResult
    token = _set_context(TaskContext(
        task_id="t1", scratch_dir=tmp_path, file_access=FileAccess.NONE
    ))
    try:
        ms = MethodState(fn=lambda: "result!", to_state="done")
        task = _make_task(tmp_path)
        result = await ms.execute("mstate", task)
        assert result.output == "result!"
        assert result.error is None
        assert result.payload == {}
    finally:
        from smagentic.context import _current
        _current.reset(token)


@pytest.mark.asyncio
async def test_method_state_error_with_error_state(tmp_path):
    """MethodState captures exception into StateResult when error_state is set."""
    token = _set_context(TaskContext(
        task_id="t1", scratch_dir=tmp_path, file_access=FileAccess.NONE
    ))
    try:
        def boom():
            raise ValueError("oops")

        ms = MethodState(fn=boom, to_state="done", error_state="handle_error")
        task = _make_task(tmp_path)
        result = await ms.execute("mstate", task)
        assert result.error is not None
        assert isinstance(result.error, ValueError)
    finally:
        from smagentic.context import _current
        _current.reset(token)


@pytest.mark.asyncio
async def test_method_state_error_without_error_state_reraises(tmp_path):
    """MethodState re-raises when error_state is None."""
    token = _set_context(TaskContext(
        task_id="t1", scratch_dir=tmp_path, file_access=FileAccess.NONE
    ))
    try:
        def boom():
            raise RuntimeError("fatal")

        ms = MethodState(fn=boom, to_state="done")
        task = _make_task(tmp_path)
        with pytest.raises(RuntimeError, match="fatal"):
            await ms.execute("mstate", task)
    finally:
        from smagentic.context import _current
        _current.reset(token)

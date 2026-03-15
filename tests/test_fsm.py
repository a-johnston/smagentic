"""Tests for FSM state types and StateMachineWorkflow."""
from __future__ import annotations

import pytest

from smagentic.fsm import TerminalState, UserState, AgentState
from smagentic.fsm import MethodState, AgentConfig
from smagentic.queue import StateTask
from smagentic.context import FileAccess, TaskContext, _set_context
from pathlib import Path
from pydantic import PrivateAttr
from smagentic.providers.base import Provider
from smagentic.types import CompletionResponse, Message, TextBlock, ToolUseBlock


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


def _make_task() -> StateTask:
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
        task = _make_task()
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
        task = _make_task()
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
        task = _make_task()
        with pytest.raises(RuntimeError, match="fatal"):
            await ms.execute("mstate", task)
    finally:
        from smagentic.context import _current
        _current.reset(token)


class MockProvider2(Provider, key="mock_fsm_agent"):
    model: str = "mock"
    _responses: list[CompletionResponse] = PrivateAttr(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def complete(self, *, system, messages, tools) -> CompletionResponse:
        r = self._responses[self._index]
        self._index += 1
        return r


def _transition_response(to_state: str, msg: str, tool_id: str = "t1") -> CompletionResponse:
    return CompletionResponse(
        message=Message(role="assistant", content=[
            TextBlock(text="done"),
            ToolUseBlock(id=tool_id, name="transition", input={
                "to_state": to_state, "message": msg,
            }),
        ]),
        stop_reason="tool_use",
    )


@pytest.mark.asyncio
async def test_agent_state_returns_state_result_on_transition(tmp_path):
    """AgentState.execute() returns StateResult with to_state in payload."""
    provider = MockProvider2()
    provider._responses = [_transition_response("done", "finished")]
    config = AgentConfig(provider=provider, system_prompt="do work")
    state = AgentState(agent_config=config, transitions=["done"])
    task = _make_task()
    token = _set_context(TaskContext(task_id="t1", scratch_dir=tmp_path, file_access=FileAccess.NONE))
    try:
        result = await state.execute("work", task)
    finally:
        from smagentic.context import _current
        _current.reset(token)

    assert result.payload["to_state"] == "done"
    assert result.payload["transition_message"] == "finished"
    assert result.error is None


@pytest.mark.asyncio
async def test_agent_state_raises_on_turn_limit(tmp_path):
    """AgentState raises RuntimeError when turn_limit is exceeded."""
    # Provider always returns a text-only response (no tool calls, no transition)
    text_response = CompletionResponse(
        message=Message(role="assistant", content="thinking..."),
        stop_reason="end_turn",
    )
    provider = MockProvider2()
    # Provide enough responses for the nudge loop: 2 turns = 2 responses
    provider._responses = [text_response] * 10
    config = AgentConfig(provider=provider, system_prompt="think")
    state = AgentState(agent_config=config, transitions=["done"], turn_limit=2)
    task = _make_task()
    token = _set_context(TaskContext(task_id="t1", scratch_dir=tmp_path, file_access=FileAccess.NONE))
    try:
        with pytest.raises(RuntimeError):
            await state.execute("work", task)
    finally:
        from smagentic.context import _current
        _current.reset(token)

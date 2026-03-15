"""Tests for FSM state types and StateMachineWorkflow."""
from __future__ import annotations

import pytest

from smagentic.fsm import TerminalState, UserState, AgentState, StateMachineWorkflow
from smagentic.fsm import MethodState, AgentConfig
from smagentic.actions import StateResult, NextAction, PendingAction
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


# ---------------------------------------------------------------------------
# StateMachineWorkflow tests
# ---------------------------------------------------------------------------

def _make_smw_simple(provider) -> StateMachineWorkflow:
    config = AgentConfig(provider=provider, system_prompt="do work")
    return StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent_config=config, transitions=["done"]),
            "done": TerminalState(),
        },
    )


def test_smw_initial_action():
    provider = MockProvider2()
    wf = _make_smw_simple(provider)
    action = wf.initial_action("hello", {})
    assert action.state == "work"
    assert action.message == "hello"
    assert isinstance(action, NextAction)


def test_smw_next_routes_agent_to_terminal():
    provider = MockProvider2()
    wf = _make_smw_simple(provider)
    result = StateResult(
        state_name="work",
        output="done",
        payload={"to_state": "done", "transition_message": "finished"},
    )
    action = wf.next({"work": result})
    assert isinstance(action, NextAction)
    assert action.state is None  # done is TerminalState


def test_smw_next_routes_agent_to_agent():
    provider = MockProvider2()
    config = AgentConfig(provider=provider, system_prompt="")
    wf = StateMachineWorkflow(
        name="test",
        initial_state="a",
        states={
            "a": AgentState(agent_config=config, transitions=["b"]),
            "b": AgentState(agent_config=config, transitions=["done"]),
            "done": TerminalState(),
        },
    )
    result = StateResult(
        state_name="a",
        output="handoff",
        payload={"to_state": "b", "transition_message": "handoff"},
    )
    action = wf.next({"a": result})
    assert action.state == "b"
    assert action.message == "handoff"


def test_smw_next_routes_to_pending_action_on_user_state():
    provider = MockProvider2()
    config = AgentConfig(provider=provider, system_prompt="")
    wf = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent_config=config, transitions=["clarify"]),
            "clarify": UserState(transitions=["work"], prompt="What do you need?"),
            "done": TerminalState(),
        },
    )
    result = StateResult(
        state_name="work",
        output="Need clarification",
        payload={"to_state": "clarify", "transition_message": "Need clarification"},
    )
    action = wf.next({"work": result})
    assert isinstance(action, PendingAction)
    assert action.transitions == ["work"]
    assert action.prompt == "What do you need?"
    assert action.previous_state_name == "work"
    assert action.previous_state_message == "Need clarification"


def test_smw_next_routes_method_state_success():
    provider = MockProvider2()
    config = AgentConfig(provider=provider, system_prompt="")
    wf = StateMachineWorkflow(
        name="test",
        initial_state="validate",
        states={
            "validate": MethodState(fn=lambda: "ok", to_state="done"),
            "done": TerminalState(),
        },
    )
    result = StateResult(state_name="validate", output="ok")
    action = wf.next({"validate": result})
    assert action.state is None  # done is TerminalState


def test_smw_next_routes_method_state_error():
    provider = MockProvider2()
    config = AgentConfig(provider=provider, system_prompt="")
    exc = ValueError("bad")
    wf = StateMachineWorkflow(
        name="test",
        initial_state="validate",
        states={
            "validate": MethodState(fn=lambda: "ok", to_state="done", error_state="handle"),
            "done": TerminalState(),
            "handle": TerminalState(),
        },
    )
    result = StateResult(state_name="validate", output="", error=exc)
    action = wf.next({"validate": result})
    assert action.state is None  # handle is also TerminalState


def test_smw_validates_initial_state():
    with pytest.raises(ValueError, match="initial_state"):
        StateMachineWorkflow(
            name="test",
            initial_state="missing",
            states={"done": TerminalState()},
        )


def test_smw_validates_transition_targets():
    provider = MockProvider2()
    config = AgentConfig(provider=provider, system_prompt="")
    with pytest.raises(ValueError, match="unknown state"):
        StateMachineWorkflow(
            name="test",
            initial_state="work",
            states={
                "work": AgentState(agent_config=config, transitions=["nonexistent"]),
            },
        )


def test_smw_rejects_reserved_state_name():
    with pytest.raises(ValueError, match="__root__"):
        StateMachineWorkflow(
            name="test",
            initial_state="work",
            states={
                "work": TerminalState(),
                "__root__": TerminalState(),
            },
        )


def test_smw_file_access_for():
    provider = MockProvider2()
    config = AgentConfig(provider=provider, system_prompt="")
    wf = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent_config=config, transitions=["done"], file_access=FileAccess.READ),
            "done": TerminalState(),
        },
    )
    assert wf.file_access_for("work") == FileAccess.READ
    assert wf.file_access_for("done") == FileAccess.NONE

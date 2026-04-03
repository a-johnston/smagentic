from unittest.mock import MagicMock

import pytest
from acp.interfaces import PermissionOption, ToolCallUpdate

from smagentic.actions import Action, NextAction, PendingAction, PermissionAction
from smagentic.agents import CommonAgent
from smagentic.agents.acp.acp_agent import PermissionRequestSignal
from smagentic.agents.acp.transport import PermissionPrompt
from smagentic.messages import (
    AssistantMessage,
    TextContent,
)
from smagentic.queue import PendingTaskStep
from smagentic.task import FinalizedTaskStep, InitialTaskStep
from smagentic.tool import ToolKind
from smagentic.workflows.fsm import (
    AgentState,
    MethodState,
    StateMachineWorkflow,
    TerminalState,
    UserState,
)
from tests.helpers import MockProvider, assert_magic_roundtrip, make_transition_response


def _make_task() -> PendingTaskStep:
    return InitialTaskStep.create("test", "").next_task("state")


async def test_method_state_success():
    def foo():
        return "result!"

    ms = MethodState(fn=foo, to_state="done")
    result = await ms.execute(_make_task())
    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "done"
    assert result.previous.message == "result!"
    assert result.previous.exception is None


async def test_method_state_error_with_error_state(tmp_path):
    def boom():
        raise ValueError("oops")

    ms = MethodState(fn=boom, to_state="done", error_state="handle_error")
    result = await ms.execute(_make_task())
    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "handle_error"
    assert result.previous.message == ""
    assert "ValueError: oops" in str(result.previous.exception)


async def test_method_state_error_without_error_state_finishes(tmp_path):
    def boom():
        raise RuntimeError("fatal")

    state = MethodState(fn=boom, to_state="done")
    step = await state.execute(_make_task())
    assert isinstance(step, FinalizedTaskStep)
    assert step.state_name == "state"
    assert "RuntimeError: fatal" in str(step.exception)


async def test_agent_state_returns_state_result_on_transition(tmp_path):
    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "done"
    assert result.previous.message == "finished"
    assert result.previous.exception is None


async def test_agent_state_raises_on_hint_limit(tmp_path):
    # Provider always returns a text-only response (no tool calls, no transition)
    text_response = AssistantMessage(content=[TextContent(text="thinking...")])
    provider = MockProvider(responses=[text_response] * (AgentState.MAX_HINTS + 1))
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, transitions=["done"], state_prompt="think")
    with pytest.raises(RuntimeError, match="AgentState did not exit correctly"):
        await state.execute(_make_task())


def _make_smw_simple(provider) -> StateMachineWorkflow:
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    return StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, state_prompt="do work", transitions=["done"]),
            "done": TerminalState(),
        },
    )


def test_smw_initial_action():
    workflow = _make_smw_simple(MockProvider())
    task = workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    assert task.state_name == "work"
    assert task.previous.message == "foo"


@pytest.mark.asyncio
async def test_smw_next_routes_agent_to_terminal():
    transition = make_transition_response("done", "finished")
    workflow = _make_smw_simple(MockProvider(responses=[transition]))
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    )
    assert isinstance(action, NextAction)
    assert action.task.state_name == "done"
    assert action.task.previous.message == "finished"
    assert_magic_roundtrip(Action, action)


@pytest.mark.asyncio
async def test_smw_next_routes_to_pending_action_on_user_state():
    provider = MockProvider(responses=[make_transition_response("clarify", "Need clarification")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    agent_state = AgentState(agent=agent, state_prompt="do work", transitions=["clarify", "done"])
    workflow = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": agent_state,
            "clarify": UserState(transitions=["work"], prompt="What do you need?"),
            "done": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    )
    assert isinstance(action, PendingAction)
    assert action.prompt == "What do you need?"
    assert action.transitions == ["work"]
    assert action.task.previous.state_name == "work"
    assert action.task.previous.message == "Need clarification"
    assert_magic_roundtrip(Action, action)


@pytest.mark.asyncio
async def test_smw_next_routes_method_state_success():
    def is_ok() -> str:
        return "ok"

    workflow = StateMachineWorkflow(
        name="test",
        initial_state="validate",
        states={
            "validate": MethodState(fn=is_ok, to_state="done"),
            "done": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "is it ok?"))
    )
    assert isinstance(action, NextAction)
    assert action.task.state_name == "done"
    assert action.task.previous.message == "ok"
    assert_magic_roundtrip(Action, action)


@pytest.mark.asyncio
async def test_smw_next_routes_method_state_error():
    def is_bad() -> str:
        raise ValueError("bad")

    workflow = StateMachineWorkflow(
        name="test",
        initial_state="validate",
        states={
            "validate": MethodState(fn=is_bad, to_state="done", error_state="handle"),
            "done": TerminalState(),
            "handle": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "is it ok?"))
    )
    assert isinstance(action, NextAction)
    assert action.task.state_name == "handle"
    assert action.task.previous.message == ""
    assert "ValueError: bad" in str(action.task.previous.exception)
    assert_magic_roundtrip(Action, action)


def test_smw_validates_initial_state():
    with pytest.raises(ValueError, match="initial_state"):
        StateMachineWorkflow(
            name="test",
            initial_state="missing",
            states={"done": TerminalState()},
        )


def test_smw_validates_transition_targets():
    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="be good")
    with pytest.raises(ValueError, match="unknown state"):
        StateMachineWorkflow(
            name="test",
            initial_state="work",
            states={
                "work": AgentState(
                    agent=agent, state_prompt="do work", transitions=["nonexistent"]
                ),
            },
        )


def test_permission_action_roundtrip():
    task = _make_task()
    action = PermissionAction(
        task=task,
        permission_id="perm-123",
        prompt="Bash requests permission",
        options=[{"kind": "allow_once", "name": "allow once", "option_id": "opt-1"}],
    )
    assert_magic_roundtrip(Action, action)


def test_permission_action_resolve():
    task = _make_task()
    called_with: list[str | None] = []
    action = PermissionAction(
        task=task,
        permission_id="perm-123",
        prompt="Bash requests permission",
        options=[{"kind": "allow_once", "name": "allow once", "option_id": "opt-1"}],
    )
    action._resolve = lambda opt: called_with.append(opt)
    action.resolve("opt-1")
    assert called_with == ["opt-1"]


def test_permission_action_resolve_without_handler_raises():
    task = _make_task()
    action = PermissionAction(task=task, permission_id="p", prompt="", options=[])
    with pytest.raises(RuntimeError, match="no resolve handler"):
        action.resolve()


def _make_prompt(permission_id: str = "perm-1") -> PermissionPrompt:
    return PermissionPrompt(
        permission_id=permission_id,
        title="Bash",
        kind=ToolKind.Execute,
        options=[PermissionOption(kind="allow_once", name="allow once", option_id="opt-1")],
        tool_call=MagicMock(spec=ToolCallUpdate),
        _resolve=lambda opt: None,
    )


async def test_agent_state_returns_permission_action_on_signal():
    """AgentState.execute() catches PermissionRequestSignal and returns PermissionAction."""
    prompt = _make_prompt()

    async def mock_call(messages, *tools, session=None):
        raise PermissionRequestSignal(prompt)

    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="test")
    object.__setattr__(agent, "call", mock_call)

    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result, PermissionAction)
    assert result.permission_id == "perm-1"
    assert result.prompt == "Bash requests permission"
    assert len(result.options) == 1
    assert result.options[0]["option_id"] == "opt-1"


async def test_smw_process_step_passes_through_permission_action():
    """process_step() passes PermissionAction through directly."""
    prompt = _make_prompt()

    async def mock_call(messages, *tools, session=None):
        raise PermissionRequestSignal(prompt)

    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="test")
    object.__setattr__(agent, "call", mock_call)

    workflow = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, state_prompt="do work", transitions=["done"]),
            "done": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    )
    assert isinstance(action, PermissionAction)
    assert action.permission_id == "perm-1"
    assert_magic_roundtrip(Action, action)

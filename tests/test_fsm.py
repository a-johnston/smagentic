import pytest

from smagentic.actions import NextAction, PendingAction
from smagentic.agent import Agent
from smagentic.messages import (
    AssistantMessage,
    TextContent,
    ToolCall,
)
from smagentic.queue import PendingTaskStep
from smagentic.task import FinalizedTaskStep
from smagentic.workflows.fsm import (
    AgentState,
    MethodState,
    StateMachineWorkflow,
    TerminalState,
    UserState,
)

from .helpers import MockProvider


def _make_task() -> PendingTaskStep:
    return FinalizedTaskStep.create_initial("test", "").next_task("state")


@pytest.mark.asyncio
async def test_method_state_success():
    def foo():
        return "result!"

    ms = MethodState(fn=foo, to_state="done")
    result = await ms.execute(_make_task())
    assert result.state_name == "done"
    assert result.previous.message == "result!"
    assert result.previous.exception is None


@pytest.mark.asyncio
async def test_method_state_error_with_error_state(tmp_path):
    def boom():
        raise ValueError("oops")

    ms = MethodState(fn=boom, to_state="done", error_state="handle_error")
    result = await ms.execute(_make_task())
    assert result.state_name == "handle_error"
    assert result.previous.message == ""
    assert str(result.previous.exception) == "ValueError('oops')"


@pytest.mark.asyncio
async def test_method_state_error_without_error_state_finishes(tmp_path):
    def boom():
        raise RuntimeError("fatal")

    state = MethodState(fn=boom, to_state="done")
    step = await state.execute(_make_task())
    assert isinstance(step, FinalizedTaskStep)
    assert step.state_name == "state"
    assert step.exception == "RuntimeError('fatal')"


def _transition_response(to_state: str, msg: str, tool_id: str = "t1") -> AssistantMessage:
    return AssistantMessage(
        content=[
            TextContent(text="done"),
            ToolCall(
                id=tool_id,
                name="transition",
                kwargs={
                    "to_state": to_state,
                    "message": msg,
                },
            ),
        ],
    )


@pytest.mark.asyncio
async def test_agent_state_returns_state_result_on_transition(tmp_path):
    provider = MockProvider(responses=[_transition_response("done", "finished")])
    agent = Agent(provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert result.state_name == "done"
    assert result.previous.message == "finished"
    assert result.previous.exception is None


@pytest.mark.asyncio
async def test_agent_state_raises_on_hint_limit(tmp_path):
    # Provider always returns a text-only response (no tool calls, no transition)
    text_response = AssistantMessage(content=[TextContent(text="thinking...")])
    provider = MockProvider(responses=[text_response] * (AgentState.MAX_HINTS + 1))
    agent = Agent(provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, transitions=["done"], state_prompt="think")
    with pytest.raises(RuntimeError, match="AgentState did not exit correctly"):
        await state.execute(_make_task())


def _make_smw_simple(provider) -> StateMachineWorkflow:
    agent = Agent(provider=provider, system_prompt="be good")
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
    task = workflow.get_initial_step("foo")
    assert task.state_name == "work"
    assert task.previous.message == "foo"


@pytest.mark.asyncio
async def test_smw_next_routes_agent_to_terminal():
    transition = _transition_response("done", "finished")
    workflow = _make_smw_simple(MockProvider(responses=[transition]))
    action = await workflow.process_step(workflow.get_initial_step("foo"))
    assert isinstance(action, NextAction)
    assert action.task.state_name == "done"
    assert action.task.previous.message == "finished"


@pytest.mark.asyncio
async def test_smw_next_routes_to_pending_action_on_user_state():
    provider = MockProvider(responses=[_transition_response("clarify", "Need clarification")])
    agent = Agent(provider=provider, system_prompt="be good")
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
    action = await workflow.process_step(workflow.get_initial_step("foo"))
    assert isinstance(action, PendingAction)
    assert action.prompt == "What do you need?"
    assert action.transitions == ["work"]
    assert action.task.previous.state_name == "work"
    assert action.task.previous.message == "Need clarification"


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
    action = await workflow.process_step(workflow.get_initial_step("is it ok?"))
    assert isinstance(action, NextAction)
    assert action.task.state_name == "done"
    assert action.task.previous.message == "ok"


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
    action = await workflow.process_step(workflow.get_initial_step("is it ok?"))
    assert isinstance(action, NextAction)
    assert action.task.state_name == "handle"
    assert action.task.previous.message == ""
    assert action.task.previous.exception == "ValueError('bad')"


def test_smw_validates_initial_state():
    with pytest.raises(ValueError, match="initial_state"):
        StateMachineWorkflow(
            name="test",
            initial_state="missing",
            states={"done": TerminalState()},
        )


def test_smw_validates_transition_targets():
    agent = Agent(provider=MockProvider(), system_prompt="be good")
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

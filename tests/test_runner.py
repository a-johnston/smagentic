import pytest

from smagentic import Agent, Runner, TaskStatus
from smagentic.actions import StopAction  # new import location
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState

from .helpers import MockProvider, make_transition_response


@pytest.mark.asyncio
async def test_single_state_to_terminal():
    provider = MockProvider(responses=[make_transition_response("done", "Here is the output")])
    agent = Agent(name="agent", provider=provider, system_prompt="be good")
    workflow = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["done"], state_prompt="do work"),
            "done": TerminalState(prompt="done"),
        },
    )
    result = await Runner().run(workflow, "Do something")

    assert result.status == TaskStatus.SUCCESS
    assert isinstance(result.last_action, StopAction)
    assert result.last_action.task.message == "done"
    assert result.last_action.task.step == 2
    assert result.last_action.task.previous.message == "Here is the output"
    assert result.last_action.task.previous.step == 1


@pytest.mark.asyncio
async def test_revision_cycle():
    impl_provider = MockProvider(
        responses=[
            make_transition_response("review", "initial code", tool_id="t1"),
            make_transition_response("review", "revised code", tool_id="t3"),
        ]
    )
    review_provider = MockProvider(
        responses=[
            make_transition_response("implement", "Please improve error handling", tool_id="t2"),
            make_transition_response("done", "Approved: revised code", tool_id="t4"),
        ]
    )
    impl_agent = Agent(name="impl", provider=impl_provider, system_prompt="be good")
    review_agent = Agent(name="review", provider=review_provider, system_prompt="be bad")
    workflow = StateMachineWorkflow(
        name="review_cycle",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent=impl_agent, state_prompt="implement", transitions=["review", "done"]
            ),
            "review": AgentState(
                agent=review_agent, state_prompt="review", transitions=["implement", "done"]
            ),
            "done": TerminalState(),
        },
    )
    result = await Runner().run(workflow, "Do something")

    assert result.status == TaskStatus.SUCCESS
    assert result.last_action.task.step == 5
    assert result.last_action.task.previous.message == "Approved: revised code"


@pytest.mark.asyncio
async def test_result_carries_stop_action():
    provider = MockProvider(responses=[make_transition_response("done", "output")])
    agent = Agent(name="agent", provider=provider, system_prompt="")
    workflow = StateMachineWorkflow(
        name="test_shape",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )
    result = await Runner().run(workflow, "go")
    assert isinstance(result.last_action, StopAction)
    assert result.last_action.task.message == ""

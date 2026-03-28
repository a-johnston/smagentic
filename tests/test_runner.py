import pytest

from smagentic import Agent, Runner
from smagentic.actions import Action, PendingAction, StopAction
from smagentic.task import InitialTaskStep
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState, UserState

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

    assert isinstance(result, StopAction)
    assert result.task.message == "done"
    assert result.task.step == 2
    assert result.task.previous.message == "Here is the output"
    assert result.task.previous.step == 1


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

    assert isinstance(result, StopAction)
    assert result.task.step == 5
    assert result.task.previous.message == "Approved: revised code"


@pytest.mark.asyncio
async def test_run_returns_stop_action():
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
    assert isinstance(result, StopAction)
    assert result.task.message == ""


@pytest.mark.asyncio
async def test_pending_action_result():
    provider = MockProvider(responses=[make_transition_response("ask_user", "first output")])
    agent = Agent(name="agent", provider=provider, system_prompt="")
    workflow = StateMachineWorkflow(
        name="test_pending",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["ask_user"], state_prompt=""),
            "ask_user": UserState(prompt="What do you want?", transitions=["done"]),
            "done": TerminalState(),
        },
    )
    result = await Runner().run(workflow, "start")
    assert isinstance(result, PendingAction)
    assert result.prompt == "What do you want?"
    assert result.transitions == ["done"]


@pytest.mark.asyncio
async def test_runner_actions_iterator():
    """runner.actions() yields all actions including NextAction intermediates."""
    provider = MockProvider(responses=[make_transition_response("done", "out")])
    agent = Agent(name="agent", provider=provider, system_prompt="")
    workflow = StateMachineWorkflow(
        name="test_iter",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )
    runner = Runner()
    runner.start(workflow)
    initial = InitialTaskStep.create(workflow_name=workflow.name, message="go")
    pending_step = workflow.process_initial_step(initial)
    await runner.submit(pending_step)

    seen: list[Action] = []
    async for action in runner.actions():
        seen.append(action)
        if isinstance(action, (StopAction, PendingAction)):
            break

    await runner.stop()
    assert any(isinstance(a, StopAction) for a in seen)

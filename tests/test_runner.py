import pytest

from smagentic import CommonAgent, Runner
from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.task import InitialTaskStep
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState, UserState
from tests.helpers import MockProvider, make_transition_response, runner_in_context


@pytest.mark.asyncio
async def test_single_state_to_terminal():
    provider = MockProvider(responses=[make_transition_response("done", "Here is the output")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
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
    impl_agent = CommonAgent(name="impl", provider=impl_provider, system_prompt="be good")
    review_agent = CommonAgent(name="review", provider=review_provider, system_prompt="be bad")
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
    agent = CommonAgent(name="agent", provider=provider, system_prompt="")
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
    agent = CommonAgent(name="agent", provider=provider, system_prompt="")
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
    provider = MockProvider(responses=[make_transition_response("done", "out")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="")
    workflow = StateMachineWorkflow(
        name="test_iter",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )
    initial = InitialTaskStep.create(workflow_name=workflow.name, message="go")
    pending_step = workflow.process_initial_step(initial)

    async with runner_in_context(workflow) as app_ctx:
        runner = app_ctx.runner
        listener_a = runner.actions(StopAction)
        listener_b = runner.actions()
        listener_c = runner.actions((NextAction, StopAction))
        future = await runner.submit(pending_step)
        last_action = await future

    seen_a = [action async for action in listener_a]
    seen_b = [action async for action in listener_b]
    seen_c = [action async for action in listener_c]

    assert len(seen_a) == 1
    assert isinstance(seen_a[0], StopAction)
    assert seen_a[0] == last_action

    assert {type(action) for action in seen_b} == {NextAction, StopAction}
    assert len(seen_b) == 3  # Initial next action, transition, termination

    assert {type(action) for action in seen_c} == {NextAction, StopAction}
    assert len(seen_c) == 3

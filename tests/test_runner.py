import tempfile

import pytest

from smagentic import Agent, Runner, TaskStatus
from smagentic.actions import StopAction  # new import location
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
    assert isinstance(result.last_action, StopAction)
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


def test_task_store_roundtrip():
    from smagentic.actions import PendingAction
    from smagentic.store import TaskStore
    from smagentic.task import PendingTaskStep

    step = PendingTaskStep(workflow_name="wf", state_name="ask")
    action = PendingAction(task=step, prompt="What next?", transitions=["a", "b"])
    with tempfile.TemporaryDirectory() as d:
        store = TaskStore(directory=d)
        store.save(action)
        loaded = store.load(step.task_id)
    assert loaded.task.task_id == step.task_id
    assert loaded.task.workflow_name == "wf"
    assert loaded.prompt == "What next?"
    assert loaded.transitions == ["a", "b"]


@pytest.mark.asyncio
async def test_pending_action_stored_and_result_emitted():
    from smagentic.actions import PendingAction
    from smagentic.store import TaskStore
    from smagentic.task import InitialTaskStep
    from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState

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
    with tempfile.TemporaryDirectory() as d:
        store = TaskStore(directory=d)
        runner = Runner()
        runner.start(workflow, store=store)
        initial = InitialTaskStep.create(workflow_name=workflow.name, message="start")
        pending_step = workflow.process_initial_step(initial)
        future = await runner.submit(pending_step)
        result = await future
        await runner.stop()

        assert result.status == TaskStatus.PENDING_INPUT
        assert isinstance(result.last_action, PendingAction)
        assert result.last_action.prompt == "What do you want?"
        assert result.last_action.transitions == ["done"]
        assert store.exists(result.task_id)

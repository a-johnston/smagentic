"""Tests for sub-workflow spawning."""

import pytest

from smagentic import CommonAgent, Runner
from smagentic.actions import NextAction, StopAction
from smagentic.context import RunnerContext, reset_runner_context, use_runner_context
from smagentic.messages import AssistantMessage, TextContent, ToolCall
from smagentic.store.store import MemoryTaskStore
from smagentic.task import InitialTaskStep, PendingTaskStep, SpawnResult
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState
from smagentic.workflows.fsm.agent_state import make_spawn_tool
from tests.helpers import MockProvider, make_transition_response

# --- SpawnResult model ---


def test_spawn_result_fields():
    r = SpawnResult(workflow_name="build", status="success", last_message="done")
    assert r.workflow_name == "build"
    assert r.status == "success"
    assert r.last_message == "done"


# --- make_spawn_tool ---


def _make_task() -> PendingTaskStep:
    return InitialTaskStep.create("parent", "go").next_task("dispatch")


def _make_simple_workflow() -> StateMachineWorkflow:
    provider = MockProvider(responses=[make_transition_response("done", "built")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="")
    return StateMachineWorkflow(
        name="child",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )


def test_spawn_tool_validates_workflow_name():
    task = _make_task()
    spawned: list[PendingTaskStep] = []
    tool = make_spawn_tool({"child": _make_simple_workflow()}, task, spawned)

    with pytest.raises(ValueError, match="Unknown workflow 'nonexistent'"):
        tool(workflow_name="nonexistent", message="go")


def test_spawn_tool_creates_pending_step():
    task = _make_task()
    spawned: list[PendingTaskStep] = []
    workflow = _make_simple_workflow()
    tool = make_spawn_tool({"child": workflow}, task, spawned)

    result = tool(workflow_name="child", message="build this")

    assert len(spawned) == 1
    assert spawned[0].workflow_name == "child"
    assert spawned[0].state_name == "work"  # initial_state of child workflow
    assert "Spawned workflow 'child'" in result


def test_spawn_tool_records_task_id():
    task = _make_task()
    spawned: list[PendingTaskStep] = []
    tool = make_spawn_tool({"child": _make_simple_workflow()}, task, spawned)

    tool(workflow_name="child", message="go")

    assert len(task.spawned_task_ids) == 1
    assert task.spawned_task_ids[0] == spawned[0].task_id


def test_spawn_tool_multiple_spawns():
    task = _make_task()
    spawned: list[PendingTaskStep] = []
    tool = make_spawn_tool({"child": _make_simple_workflow()}, task, spawned)

    tool(workflow_name="child", message="task 1")
    tool(workflow_name="child", message="task 2")

    assert len(spawned) == 2
    assert len(task.spawned_task_ids) == 2
    assert spawned[0].task_id != spawned[1].task_id


def test_spawn_tool_inherits_parent_context():
    task = _make_task()
    task.context["project"] = "alpha"
    spawned: list[PendingTaskStep] = []
    tool = make_spawn_tool({"child": _make_simple_workflow()}, task, spawned)

    tool(workflow_name="child", message="go")

    # The spawned task's context should include parent context
    assert spawned[0].context.get("project") == "alpha"


# --- resolve_spawns on MemoryTaskStore ---


async def test_resolve_spawns_all_complete():
    store = MemoryTaskStore()
    child_task = InitialTaskStep.create("child", "").next_task("work").finalize("built")
    await store.update(StopAction(task=child_task))

    results = await store.resolve_spawns([child_task.task_id])
    assert results is not None
    assert child_task.task_id in results
    assert results[child_task.task_id].status == "success"
    assert results[child_task.task_id].last_message == "built"


async def test_resolve_spawns_not_all_complete():
    store = MemoryTaskStore()
    child_task = InitialTaskStep.create("child", "").next_task("work")
    # Store a NextAction (still running)
    await store.update(NextAction(task=child_task))

    results = await store.resolve_spawns([child_task.task_id])
    assert results is None


async def test_resolve_spawns_unknown_task():
    store = MemoryTaskStore()
    results = await store.resolve_spawns(["nonexistent"])
    assert results is None


async def test_resolve_spawns_empty_list():
    store = MemoryTaskStore()
    results = await store.resolve_spawns([])
    assert results is not None
    assert results == {}


# --- NextAction.spawned_steps ---


def test_next_action_default_empty_spawned_steps():
    task = _make_task()
    action = NextAction(task=task)
    assert action.spawned_steps == []


def test_next_action_with_spawned_steps():
    task = _make_task()
    child_step = InitialTaskStep.create("child", "go").next_task("work")
    action = NextAction(task=task, spawned_steps=[child_step])
    assert len(action.spawned_steps) == 1
    assert action.spawned_steps[0].workflow_name == "child"


# --- PendingTaskStep.spawned_task_ids ---


def test_pending_task_step_default_empty_spawned_ids():
    task = _make_task()
    assert task.spawned_task_ids == []


def test_spawned_ids_carried_through_next_task():
    task = _make_task()
    task.spawned_task_ids = ["id-1", "id-2"]
    finalized = task.finalize("done")
    next_step = finalized.next_task("review", spawned_task_ids=task.spawned_task_ids)
    assert next_step.spawned_task_ids == ["id-1", "id-2"]


# --- Integration: spawn tool injected into AgentState ---


def _make_spawn_response(workflow_name: str, message: str, tool_id: str = "s1") -> AssistantMessage:
    """Create a response that calls spawn_workflow (non-exiting tool)."""
    return AssistantMessage(
        content=[
            TextContent(text="spawning"),
            ToolCall(
                id=tool_id,
                name="spawn_workflow",
                kwargs={"workflow_name": workflow_name, "message": message},
            ),
        ]
    )


async def test_agent_state_injects_spawn_tool_when_runner_context_set():
    """When RunnerContext has workflows, the spawn_workflow tool should be available."""
    provider = MockProvider(
        responses=[
            _make_spawn_response("child", "build this"),
            make_transition_response("done", "dispatched"),
        ]
    )
    agent = CommonAgent(name="agent", provider=provider, system_prompt="")
    state = AgentState(agent=agent, transitions=["done"], state_prompt="dispatch work")

    child_workflow = _make_simple_workflow()
    task = _make_task()
    spawned_steps: list[PendingTaskStep] = []

    token = use_runner_context(RunnerContext(workflows={"child": child_workflow}))
    try:
        result = await state.execute(task, spawned_steps=spawned_steps)
    finally:
        reset_runner_context(token)

    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "done"
    assert len(spawned_steps) == 1
    assert spawned_steps[0].workflow_name == "child"
    # The spawned IDs should be carried forward to the result step
    assert len(result.spawned_task_ids) == 1
    assert result.spawned_task_ids[0] == spawned_steps[0].task_id

    # Verify spawn_workflow was in the tools list
    assert "spawn_workflow" in provider.tools_in_calls[0]


async def test_agent_state_without_runner_context_no_spawn_tool():
    """When no RunnerContext is set, spawn_workflow should not be available."""
    provider = MockProvider(responses=[make_transition_response("done", "done")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="")
    state = AgentState(agent=agent, transitions=["done"], state_prompt="work")

    task = _make_task()
    await state.execute(task)

    assert "spawn_workflow" not in provider.tools_in_calls[0]


# --- Integration: full runner with spawn ---


async def test_runner_spawn_and_collect():
    """End-to-end: parent spawns a child workflow, waits for it, then completes."""
    # Child workflow: single state → terminal
    child_provider = MockProvider(responses=[make_transition_response("done", "child result")])
    child_agent = CommonAgent(name="child-agent", provider=child_provider, system_prompt="")
    child_workflow = StateMachineWorkflow(
        name="child",
        initial_state="work",
        states={
            "work": AgentState(agent=child_agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )

    # Parent workflow: dispatch (spawns child) → review → terminal
    # First call: spawn child then transition to review
    # Second call (review): just transition to done
    parent_dispatch_provider = MockProvider(
        responses=[
            _make_spawn_response("child", "do the work"),
            make_transition_response("review", "spawned child", tool_id="t2"),
        ]
    )
    parent_review_provider = MockProvider(
        responses=[make_transition_response("done", "all good", tool_id="t3")]
    )
    dispatch_agent = CommonAgent(
        name="dispatch-agent", provider=parent_dispatch_provider, system_prompt=""
    )
    review_agent = CommonAgent(
        name="review-agent", provider=parent_review_provider, system_prompt=""
    )
    parent_workflow = StateMachineWorkflow(
        name="parent",
        initial_state="dispatch",
        states={
            "dispatch": AgentState(
                agent=dispatch_agent, transitions=["review"], state_prompt="spawn work"
            ),
            "review": AgentState(
                agent=review_agent, transitions=["done"], state_prompt="review results"
            ),
            "done": TerminalState(),
        },
    )

    runner = Runner()
    async with runner.start(parent_workflow, child_workflow):
        initial = InitialTaskStep.create(workflow_name="parent", message="start")
        task = parent_workflow.process_initial_step(initial)
        future = await runner.submit(task)
        result = await future

    assert isinstance(result, StopAction)
    assert result.task.workflow_name == "parent"
    # The review step should have spawn results in context
    review_step = result.task.previous  # review → done finalized
    assert "__spawn_results__" in review_step.context


async def test_runner_blocked_task_requeued_on_child_completion():
    """A parent task blocked on spawned children gets re-queued when child finishes."""
    child_provider = MockProvider(responses=[make_transition_response("done", "built")])
    child_agent = CommonAgent(name="child-agent", provider=child_provider, system_prompt="")
    child_workflow = StateMachineWorkflow(
        name="child",
        initial_state="work",
        states={
            "work": AgentState(agent=child_agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )

    parent_provider = MockProvider(
        responses=[
            _make_spawn_response("child", "build"),
            make_transition_response("done", "dispatched", tool_id="t2"),
        ]
    )
    dispatch_agent = CommonAgent(name="dispatch", provider=parent_provider, system_prompt="")
    parent_workflow = StateMachineWorkflow(
        name="parent",
        initial_state="dispatch",
        states={
            "dispatch": AgentState(agent=dispatch_agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )

    # Use a runner that can handle both workflows
    runner = Runner()
    async with runner.start(parent_workflow, child_workflow):
        initial = InitialTaskStep.create(workflow_name="parent", message="go")
        task = parent_workflow.process_initial_step(initial)
        future = await runner.submit(task)
        result = await future

    assert isinstance(result, StopAction)
    assert result.task.workflow_name == "parent"

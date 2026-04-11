import pytest

from smagentic.actions import NextAction, StopAction
from smagentic.agents import CommonAgent
from smagentic.context import AppContext, use_app_context
from smagentic.messages import AssistantMessage, TextContent, ToolCall
from smagentic.store.store import MemoryTaskStore
from smagentic.task import PendingTaskStep, SpawnResult, Task
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState
from smagentic.workflows.fsm.agent_state import make_spawn_tool
from tests.helpers import MockProvider, make_transition_response, runner_in_context


def test_spawn_result_fields():
    r = SpawnResult(workflow_name="build", status="success", last_message="done")
    assert r.workflow_name == "build"
    assert r.status == "success"
    assert r.last_message == "done"


def _make_task() -> Task[PendingTaskStep]:
    return Task.create("parent", "go").map_step(lambda s: s.next_step("dispatch"))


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


async def test_spawn_tool_validates_workflow_name():
    task = _make_task()
    tool = make_spawn_tool(task)

    with (
        use_app_context(AppContext.create()),
        pytest.raises(ValueError, match="Unknown workflow 'nonexistent'"),
    ):
        await tool(workflow_name="nonexistent", message="go")


async def test_spawn_tool_creates_pending_step():
    task = _make_task()
    workflow = _make_simple_workflow()
    async with runner_in_context(workflow) as app_ctx:
        tool = make_spawn_tool(task)
        result = await tool(workflow_name="child", message="build this")
        actions = [x async for x in app_ctx.runner.actions(NextAction, stop_at=StopAction)]
        tool = make_spawn_tool(task)
    assert len(task.step.spawned_task_ids) == 1
    assert len(actions) == 2
    assert actions[0].task.workflow_name == "child"
    assert actions[0].task.step.state_name == "work"
    assert "Spawned workflow 'child'" in result


async def test_spawn_tool_multiple_spawns():
    task = _make_task()
    workflow = _make_simple_workflow()
    async with runner_in_context(workflow):
        tool = make_spawn_tool(task)

        await tool(workflow_name="child", message="task 1")
        await tool(workflow_name="child", message="task 2")

        assert len(task.step.spawned_task_ids) == 2
        assert task.step.spawned_task_ids[0] != task.step.spawned_task_ids[1]


async def test_resolve_spawns_all_complete():
    store = MemoryTaskStore()
    child = Task.create("child", "").map_step(lambda s: s.next_step("work"))
    child = child.map_step(lambda s: s.finalize("built"))
    await store.update(StopAction(task=child))

    results = await store.resolve_spawns([child.task_id])
    assert results is not None
    assert child.task_id in results
    assert results[child.task_id].status == "success"
    assert results[child.task_id].last_message == "built"


async def test_resolve_spawns_not_all_complete():
    store = MemoryTaskStore()
    child = Task.create("child", "").map_step(lambda s: s.next_step("work"))
    # Store a NextAction (still running)
    await store.update(NextAction(task=child))

    results = await store.resolve_spawns([child.task_id])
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


def test_pending_task_step_default_empty_spawned_ids():
    task = _make_task()
    assert task.step.spawned_task_ids == []


def test_spawned_ids_accessed_as_dependencies():
    """Spawned IDs on a finalized step become the next step's dependencies."""
    task = _make_task()
    task.step.spawned_task_ids = ["id-1", "id-2"]
    finalized = task.step.finalize("done")
    next_step = finalized.next_step("review")
    assert next_step.dependencies == ["id-1", "id-2"]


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


async def test_agent_state_injects_spawn_tool_when_app_context_set():
    """When AppContext has workflows, the spawn_workflow tool should be available."""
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

    async with runner_in_context(child_workflow):
        result = await state.execute(task)

    assert isinstance(result.step, PendingTaskStep)
    assert result.step.state_name == "done"
    assert len(task.step.spawned_task_ids) == 1
    assert "spawn_workflow" in provider.tools_in_calls[0]


async def test_agent_state_without_app_context_no_spawn_tool():
    """When no AppContext is set, spawn_workflow should not be available."""
    provider = MockProvider(responses=[make_transition_response("done", "done")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="")
    state = AgentState(agent=agent, transitions=["done"], state_prompt="work")

    task = _make_task()
    await state.execute(task)

    assert "spawn_workflow" not in provider.tools_in_calls[0]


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

    async with runner_in_context(parent_workflow, child_workflow) as app_ctx:
        result = await app_ctx.runner.run(parent_workflow, "start")

    assert isinstance(result, StopAction)
    assert result.task.workflow_name == "parent"
    # The review step should have spawn results in context
    assert "__spawn_results__" in result.task.context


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

    async with runner_in_context(parent_workflow, child_workflow) as app_ctx:
        result = await app_ctx.runner.run(parent_workflow, "go")

    assert isinstance(result, StopAction)
    assert result.task.workflow_name == "parent"

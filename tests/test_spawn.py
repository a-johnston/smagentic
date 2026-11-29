import asyncio

import pytest

from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.context import AppContext
from smagentic.store import MemoryTaskStore
from smagentic.task import PendingTaskStep, Revision, SpawnResult, Task
from smagentic.workflows.fsm import (
    MethodContext,
    MethodState,
    StateMachineWorkflow,
    TerminalState,
    UserState,
)
from tests.helpers import runner_in_context

BASE = Revision(source="host", name="main", id="0" * 40)


def _rev(name: str) -> Revision:
    return Revision(source=f"fake-{name}", name=name, id=name * 40)


class ProducingState(MethodState, key="producing"):
    """A method state that records a produced revision named after its result."""

    async def execute(self, task):
        result = await super().execute(task)
        message = result.step.previous.message
        previous = result.step.previous.model_copy(update={"produced": _rev(message)})
        return result.with_step(result.step.model_copy(update={"maybe_previous": previous}))


def _child_workflow(delay: float = 0.0) -> StateMachineWorkflow:
    async def build(ctx: MethodContext) -> str:
        await asyncio.sleep(delay)
        return ctx.task.step.previous.message  # "a", "b", ...

    return StateMachineWorkflow(
        name="child",
        initial_state="work",
        states={"work": ProducingState(fn=build, to_state="done"), "done": TerminalState()},
    )


def _make_task() -> Task[PendingTaskStep]:
    return Task.create("parent", "go").map_step(lambda s: s.next_step("dispatch"))


def test_spawn_result_fields():
    r = SpawnResult(workflow_name="build", status="success", last_message="done")
    assert r.produced is None


async def test_run_workflow_validates_workflow_name():
    app = AppContext.create()
    with pytest.raises(ValueError, match="Unknown workflow 'nonexistent'"):
        await app.run_workflow("nonexistent", "go", parent_task=_make_task(), base=None)


async def test_run_workflow_records_child():
    parent = _make_task()
    async with runner_in_context(_child_workflow()) as app_ctx:
        listener = app_ctx.runner.actions(NextAction, stop_at=StopAction)
        child_id = await app_ctx.run_workflow("child", "a", parent_task=parent, base=BASE)
        actions = [x async for x in listener]
    assert parent.step.spawned_task_ids == [child_id]
    first = actions[0].task
    assert first.task_id == child_id
    assert first.parent_task_id == parent.task_id
    assert first.base == BASE
    assert first.step.start == BASE
    assert first.step.state_name == "work"


def test_spawned_ids_accessed_as_dependencies():
    task = _make_task()
    task.step.spawned_task_ids = ["id-1", "id-2"]
    assert task.step.finalize("done").next_step("review").dependencies == ["id-1", "id-2"]


async def test_parent_waits_for_children_and_imports_their_revisions():
    seen: list[Task] = []

    async def dispatch(ctx: MethodContext) -> str:
        assert ctx.app is not None
        for message in ("a", "b"):
            await ctx.app.run_workflow("child", message, parent_task=ctx.task, base=BASE)
        return "dispatched"

    def merge(ctx: MethodContext) -> str:
        seen.append(ctx.task)
        return "merged"

    parent = StateMachineWorkflow(
        name="parent",
        initial_state="dispatch",
        states={
            "dispatch": MethodState(fn=dispatch, to_state="merge"),
            "merge": MethodState(fn=merge, to_state="done"),
            "done": TerminalState(),
        },
    )
    store = MemoryTaskStore()
    async with runner_in_context(parent, _child_workflow(delay=0.05), store=store) as app_ctx:
        task_id = await app_ctx.runner.submit_new(parent, "go")
        result = await app_ctx.runner.get_future(task_id)

    assert isinstance(result, StopAction)
    assert result.task.step.previous.message == "merged"
    (merge_task,) = seen
    assert merge_task.step.imports == [_rev("a"), _rev("b")]
    spawn_results = merge_task.step.spawn_results
    assert len(spawn_results) == 2
    for child_id, child_result in spawn_results.items():
        child = await store.get(child_id)
        assert isinstance(child, StopAction)
        assert child_result.status == "success"
        assert child_result.produced == child.task.latest_produced()
    assert "__spawn_results__" not in merge_task.context


async def test_user_state_waits_for_children_and_hands_their_results_on():
    seen: list[Task] = []

    async def dispatch(ctx: MethodContext) -> str:
        assert ctx.app is not None
        await ctx.app.run_workflow("child", "a", parent_task=ctx.task, base=BASE)
        return "dispatched"

    def merge(ctx: MethodContext) -> str:
        seen.append(ctx.task)
        return "merged"

    parent = StateMachineWorkflow(
        name="parent",
        initial_state="dispatch",
        states={
            "dispatch": MethodState(fn=dispatch, to_state="approve"),
            "approve": UserState(transitions=["merge"]),
            "merge": MethodState(fn=merge, to_state="done"),
            "done": TerminalState(),
        },
    )
    store = MemoryTaskStore()
    async with runner_in_context(parent, _child_workflow(delay=0.2), store=store) as app_ctx:
        task_id = await app_ctx.runner.submit_new(parent, "go")
        waiting = await app_ctx.runner.get_future(task_id)

        # The user gate is reached only once the child is done, with its results.
        assert isinstance(waiting, PendingAction), waiting
        (child_id,) = waiting.task.step.dependencies
        assert isinstance(await store.get(child_id), StopAction)
        assert waiting.task.step.imports == [_rev("a")]
        assert list(waiting.task.step.spawn_results) == [child_id]

        approve = parent.states["approve"]
        assert isinstance(approve, UserState)
        replied = approve.apply_user_input(waiting.task, "merge", "go ahead")
        result = await (await app_ctx.runner.submit(replied))

    assert isinstance(result, StopAction), result
    (merge_task,) = seen
    assert merge_task.step.imports == [_rev("a")]
    assert list(merge_task.step.spawn_results) == [child_id]


async def test_spawning_records_the_child_on_the_parents_stored_step():
    # So that a step re-run after a restart still waits for (and knows about) its children.
    store = MemoryTaskStore()
    parent = _make_task()
    async with runner_in_context(_child_workflow(), store=store) as app_ctx:
        await store.update(NextAction(task=parent.model_copy(deep=True)))  # As stored on disk
        child_id = await app_ctx.run_workflow("child", "a", parent_task=parent, base=BASE)
        stored = await store.get(parent.task_id)
    assert stored is not None
    assert stored.task.step.spawned_task_ids == [child_id]

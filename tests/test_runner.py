import asyncio

import pytest

from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.runner import Runner
from smagentic.store import ContainerRecord, MemoryTaskStore
from smagentic.task import Task
from smagentic.workflows.fsm import (
    MethodContext,
    MethodState,
    StateMachineWorkflow,
    TerminalState,
    UserState,
)
from tests.helpers import runner_in_context


def _workflow(name: str = "test", **states) -> StateMachineWorkflow:
    return StateMachineWorkflow(name=name, initial_state=next(iter(states)), states=states)


async def test_single_state_to_terminal():
    workflow = _workflow(
        work=MethodState(fn=lambda ctx: "Here is the output", to_state="done"),
        done=TerminalState(prompt="done"),
    )
    result = await Runner().run(workflow, "Do something")
    assert isinstance(result, StopAction)
    assert result.task.step.message == "done"
    assert result.task.step.previous.message == "Here is the output"


async def test_revision_cycle():
    rounds: list[str] = []

    def implement(ctx: MethodContext) -> str:
        rounds.append(ctx.task.step.previous.message)
        return f"code v{len(rounds)}"

    def review(ctx: MethodContext) -> str:
        if ctx.task.step.previous.message == "code v1":
            raise ValueError("Please improve error handling")
        return "Approved: " + ctx.task.step.previous.message

    workflow = _workflow(
        "review_cycle",
        implement=MethodState(fn=implement, to_state="review"),
        review=MethodState(fn=review, to_state="done", error_state="implement"),
        done=TerminalState(),
    )
    result = await Runner().run(workflow, "Do something")
    assert isinstance(result, StopAction)
    assert result.task.step.previous.message == "Approved: code v2"
    assert rounds == ["Do something", "Please improve error handling"]


async def test_pending_action_result():
    workflow = _workflow(
        "test_pending",
        work=MethodState(fn=lambda ctx: "first output", to_state="ask_user"),
        ask_user=UserState(prompt="What do you want?", transitions=["done"]),
        done=TerminalState(),
    )
    result = await Runner().run(workflow, "start")
    assert isinstance(result, PendingAction)
    assert result.prompt == "What do you want?"
    assert result.transitions == ["done"]


async def test_unknown_workflow_stops_task():
    workflow = _workflow(work=MethodState(fn=lambda ctx: "", to_state="done"), done=TerminalState())
    task = Task.create("missing", "go").map_step(lambda s: s.next_step("work"))
    async with runner_in_context(workflow) as app_ctx:
        result = await (await app_ctx.runner.submit(task))
    assert isinstance(result, StopAction)
    assert "Unknown workflow 'missing'" in result.task.step.message


async def test_runner_actions_iterator():
    workflow = _workflow(
        "test_iter",
        work=MethodState(fn=lambda ctx: "out", to_state="done"),
        done=TerminalState(),
    )
    task = Task.create(workflow_name=workflow.name, message="go")
    pending_task = task.with_step(workflow.process_initial_step(task.step))

    async with runner_in_context(workflow) as app_ctx:
        runner = app_ctx.runner
        listener_a = runner.actions(StopAction)
        listener_b = runner.actions()
        listener_c = runner.actions((NextAction, StopAction))
        future = await runner.submit(pending_task)
        last_action = await future

    seen_a = [action async for action in listener_a]
    seen_b = [action async for action in listener_b]
    seen_c = [action async for action in listener_c]

    assert len(seen_a) == 1
    assert isinstance(seen_a[0], StopAction)
    assert seen_a[0] == last_action
    assert {type(action) for action in seen_b} == {NextAction, StopAction}
    assert len(seen_b) == 3  # Initial next action, transition, termination
    assert len(seen_c) == 3


class FakeNodes:
    def __init__(self) -> None:
        self.released: list[str] = []
        self.closed: list[str] = []

    async def release_task(self, task_id: str) -> None:
        self.released.append(task_id)

    async def close_task(self, task_id: str) -> None:
        self.closed.append(task_id)


def _pending(workflow: StateMachineWorkflow, message: str = "go") -> Task:
    task = Task.create(workflow.name, message)
    return task.with_step(workflow.process_initial_step(task.step))


def _record(task_id: str) -> ContainerRecord:
    return ContainerRecord(
        task_id=task_id, environment="work", role="r", instance="i", harness="h", workdir="/w"
    )


def _fail(ctx: MethodContext) -> str:
    raise RuntimeError("broken")


async def test_stop_releases_nodes_and_forgets_containers():
    workflow = _workflow(work=MethodState(fn=lambda ctx: "", to_state="done"), done=TerminalState())
    nodes, store = FakeNodes(), MemoryTaskStore()
    async with runner_in_context(workflow, store=store, nodes=nodes) as app_ctx:
        task = _pending(workflow)
        await store.put_container(_record(task.task_id))
        result = await (await app_ctx.runner.submit(task))
    assert isinstance(result, StopAction)
    assert nodes.released == [task.task_id]
    assert await store.containers(task.task_id) == []


async def test_failed_task_keeps_its_containers_until_a_rerun_succeeds():
    attempts: list[str] = []

    def flaky(ctx: MethodContext) -> str:
        attempts.append("x")
        if len(attempts) == 1:
            raise RuntimeError("broken")
        return "fixed"

    workflow = _workflow(work=MethodState(fn=flaky, to_state="done"), done=TerminalState())
    nodes, store = FakeNodes(), MemoryTaskStore()
    async with runner_in_context(workflow, store=store, nodes=nodes) as app_ctx:
        task = _pending(workflow)
        await store.put_container(_record(task.task_id))
        failed = await (await app_ctx.runner.submit(task))
        assert isinstance(failed, StopAction) and failed.task.step.exception
        # Kept, to inspect and to resume in; only the sessions end.
        assert nodes.released == []
        assert nodes.closed == [task.task_id]
        assert await store.containers(task.task_id) == [_record(task.task_id)]

        # Rerun the failed step, as healing would; once it succeeds the containers go.
        rerun = failed.task.with_step(failed.task.step.previous.next_step("work"))
        result = await (await app_ctx.runner.submit(rerun))
    assert isinstance(result, StopAction) and result.task.step.exception is None
    assert nodes.released == [task.task_id]
    assert await store.containers(task.task_id) == []


async def test_release_forgets_a_failed_tasks_containers():
    workflow = _workflow(work=MethodState(fn=_fail, to_state="done"), done=TerminalState())
    nodes, store = FakeNodes(), MemoryTaskStore()
    async with runner_in_context(workflow, store=store, nodes=nodes) as app_ctx:
        task = _pending(workflow)
        await store.put_container(_record(task.task_id))
        await (await app_ctx.runner.submit(task))
        await app_ctx.runner.release(task.task_id)
    assert nodes.released == [task.task_id]
    assert await store.containers(task.task_id) == []


async def test_cancelling_a_stuck_child_wakes_its_parent():
    async def dispatch(ctx: MethodContext) -> str:
        assert ctx.app is not None
        await ctx.app.run_workflow("stuck", "a", parent_task=ctx.task, base=None)
        return "dispatched"

    never = asyncio.Event()

    async def hang(ctx: MethodContext) -> str:
        await never.wait()
        return "never"

    parent = _workflow(
        "parent", dispatch=MethodState(fn=dispatch, to_state="done"), done=TerminalState()
    )
    stuck = _workflow("stuck", hang=MethodState(fn=hang, to_state="end"), end=TerminalState())
    store = MemoryTaskStore()
    async with runner_in_context(parent, stuck, store=store, runner=Runner(num_workers=2)) as ctx:
        task = _pending(parent)
        future = await ctx.runner.submit(task)
        child_id = await _wait_for_child(store, task.task_id)
        await ctx.runner.cancel(child_id)
        result = await asyncio.wait_for(future, timeout=5)
    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None


async def _wait_for_child(store: MemoryTaskStore, parent_id: str) -> str:
    for _ in range(200):
        for action in await store.list_all():
            if action.task.parent_task_id == parent_id:
                return action.task.task_id
        await asyncio.sleep(0.01)
    raise AssertionError("no child")


async def test_finish_records_a_stop_and_releases():
    workflow = _workflow(ask=UserState(transitions=["done"]), done=TerminalState())
    nodes, store = FakeNodes(), MemoryTaskStore()
    async with runner_in_context(workflow, store=store, nodes=nodes) as app_ctx:
        task = _pending(workflow)
        await app_ctx.runner.submit(task)
        future = await app_ctx.runner.finish(task.with_step(task.step.finalize("done by hand")))
        result = await asyncio.wait_for(future, timeout=5)
    assert isinstance(result, StopAction)
    assert isinstance(await store.get(task.task_id), StopAction)
    assert nodes.released == [task.task_id]


async def test_cancel_stops_a_running_step_and_the_worker_carries_on():
    started = asyncio.Event()

    async def hang(ctx: MethodContext) -> str:
        started.set()
        await asyncio.Event().wait()
        return "never"

    slow = _workflow("slow", hang=MethodState(fn=hang, to_state="done"), done=TerminalState())
    quick = _workflow(
        "quick", work=MethodState(fn=lambda ctx: "ok", to_state="done"), done=TerminalState()
    )
    nodes, store = FakeNodes(), MemoryTaskStore()
    async with runner_in_context(slow, quick, store=store, nodes=nodes) as app_ctx:
        hung = _pending(slow)
        hung_future = await app_ctx.runner.submit(hung)
        await started.wait()
        await app_ctx.runner.cancel(hung.task_id)
        cancelled = await asyncio.wait_for(hung_future, timeout=5)
        after = await asyncio.wait_for(await app_ctx.runner.submit(_pending(quick)), timeout=5)
    assert isinstance(cancelled, StopAction)
    assert "Cancelled" in cancelled.task.step.message
    assert cancelled.task.step.exception is not None
    assert cancelled.task.step.state_name == "hang"
    assert nodes.released == [after.task.task_id]  # The cancelled task keeps its containers
    assert isinstance(after, StopAction) and after.task.step.exception is None


async def test_cancel_a_task_waiting_for_the_user():
    workflow = _workflow(ask=UserState(transitions=["done"]), done=TerminalState())
    async with runner_in_context(workflow) as app_ctx:
        task = _pending(workflow)
        await app_ctx.runner.submit(task)
        future = await app_ctx.runner.cancel(task.task_id)
        result = await asyncio.wait_for(future, timeout=5)
    assert isinstance(result, StopAction)
    assert "Cancelled" in result.task.step.message


async def test_cancel_a_stopped_task_is_refused():
    workflow = _workflow(done=TerminalState())
    async with runner_in_context(workflow) as app_ctx:
        task = _pending(workflow)
        await (await app_ctx.runner.submit(task))
        with pytest.raises(ValueError, match="not running"):
            await app_ctx.runner.cancel(task.task_id)


async def test_workers_run_tasks_in_parallel():
    running = 0
    peak = 0

    async def work(ctx: MethodContext) -> str:
        nonlocal running, peak
        running += 1
        peak = max(peak, running)
        await asyncio.sleep(0.1)
        running -= 1
        return "ok"

    workflow = _workflow(work=MethodState(fn=work, to_state="done"), done=TerminalState())
    async with runner_in_context(workflow, runner=Runner(num_workers=3)) as app_ctx:
        futures = [await app_ctx.runner.submit(_pending(workflow)) for _ in range(3)]
        await asyncio.wait_for(asyncio.gather(*futures), timeout=5)
    assert peak == 3

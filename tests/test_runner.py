from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.runner import Runner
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

    async def release_task(self, task_id: str) -> None:
        self.released.append(task_id)


async def test_stop_releases_nodes_and_forgets_containers():
    from smagentic.store import ContainerRecord, MemoryTaskStore

    workflow = _workflow(work=MethodState(fn=lambda ctx: "", to_state="done"), done=TerminalState())
    nodes, store = FakeNodes(), MemoryTaskStore()
    async with runner_in_context(workflow, store=store, nodes=nodes) as app_ctx:
        task = Task.create(workflow.name, "go")
        task = task.with_step(workflow.process_initial_step(task.step))
        record = ContainerRecord(
            task_id=task.task_id,
            environment="work",
            role="r",
            instance="i",
            harness="h",
            workdir="/w",
        )
        await store.put_container(record)
        result = await (await app_ctx.runner.submit(task))
    assert isinstance(result, StopAction)
    assert nodes.released == [task.task_id]
    assert await store.containers(task.task_id) == []

from pathlib import Path
from typing import Any, cast

import pytest

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.context import AppContext, use_app_context
from smagentic.environments import ContainerKey
from smagentic.store import MemoryTaskStore
from smagentic.task import FinalizedTaskStep, PendingTaskStep, Revision, Task
from smagentic.workflows.fsm import (
    MethodContext,
    MethodState,
    State,
    StateMachineWorkflow,
    TerminalState,
    UserState,
)
from smagentic.workflows.fsm.land import land_latest
from tests.fakes.environment import FakeEnvironment
from tests.fakes.git import commit_file, git


def _make_task(
    produced: Revision | None = None, base: Revision | None = None
) -> Task[PendingTaskStep]:
    task = Task.create("test", "", base=base).map_step(lambda s: s.next_step("state"))
    if produced is not None:
        task = task.with_step(task.step.finalize("did it", produced=produced).next_step("land"))
    return task


def _roundtrip(action: Action) -> None:
    assert Action.model_validate(action.model_dump()) == action


def _app(**environments: Any) -> AppContext:
    return AppContext(
        workflows={},
        store=MemoryTaskStore(),
        runner=cast(Any, None),
        environments=environments,
    )


async def test_method_state_success():
    seen: list[MethodContext] = []

    def foo(ctx: MethodContext) -> str:
        seen.append(ctx)
        return "result!"

    task = _make_task()
    result = await MethodState(fn=foo, to_state="done").execute(task)
    assert isinstance(result.step, PendingTaskStep)
    assert result.step.state_name == "done"
    assert result.step.previous.message == "result!"
    assert result.step.previous.exception is None
    assert seen[0].task is task
    assert seen[0].environment is None


async def test_method_state_async_callable():
    async def foo(ctx: MethodContext) -> str:
        return "async result"

    result = await MethodState(fn=foo, to_state="done").execute(_make_task())
    assert result.step.previous.message == "async result"


async def test_method_state_by_dotted_name():
    state = MethodState.model_validate(
        {"fn": "smagentic.workflows.fsm.land.land_latest", "to_state": "done", "error_state": "e"}
    )
    assert state.get_fn() is land_latest
    assert state.model_dump()["fn"] == "smagentic.workflows.fsm.land.land_latest"


async def test_method_state_error_with_error_state():
    def boom(ctx: MethodContext) -> str:
        raise ValueError("oops")

    ms = MethodState(fn=boom, to_state="done", error_state="handle_error")
    result = await ms.execute(_make_task())
    assert isinstance(result.step, PendingTaskStep)
    assert result.step.state_name == "handle_error"
    assert result.step.previous.message == "oops"
    assert "ValueError: oops" in str(result.step.previous.exception)


async def test_method_state_error_without_error_state_finishes():
    def boom(ctx: MethodContext) -> str:
        raise RuntimeError("fatal")

    result = await MethodState(fn=boom, to_state="done").execute(_make_task())
    assert isinstance(result.step, FinalizedTaskStep)
    assert result.step.state_name == "state"
    assert "RuntimeError: fatal" in str(result.step.exception)


async def test_method_state_gets_named_environment(fake_env: FakeEnvironment):
    seen: list[MethodContext] = []
    state = MethodState(
        fn=lambda ctx: seen.append(ctx) or "ok", to_state="done", environment="work"
    )
    with use_app_context(_app(work=fake_env)):
        await state.execute(_make_task())
    assert seen[0].environment is fake_env
    assert seen[0].app is not None


async def test_method_state_unknown_environment_goes_to_error_state():
    state = MethodState(fn=lambda ctx: "ok", to_state="done", error_state="e", environment="nope")
    with use_app_context(_app()):
        result = await state.execute(_make_task())
    assert result.step.state_name == "e"
    assert "Unknown environment 'nope'" in result.step.previous.message


def test_user_state_apply_user_input():
    state = UserState(transitions=["land", "implement"], prompt="Approve?")
    task = _make_task()
    nxt = state.apply_user_input(task, "land", "looks good")
    assert nxt.step.state_name == "land"
    assert nxt.step.previous.message == "looks good"
    with pytest.raises(ValueError, match="Illegal transition 'done'"):
        state.apply_user_input(task, "done", "x")


async def test_terminal_state_finalizes_with_prompt():
    result = await TerminalState(prompt="all done").execute(_make_task())
    assert isinstance(result.step, FinalizedTaskStep)
    assert result.step.message == "all done"


def _make_pending_task(workflow: StateMachineWorkflow, message: str) -> Task[PendingTaskStep]:
    task = Task.create(workflow.name, message)
    return task.with_step(workflow.process_initial_step(task.step))


def _method_workflow(fn, **states) -> StateMachineWorkflow:
    return StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={"work": MethodState(fn=fn, to_state="done", error_state="handle"), **states},
    )


def test_smw_initial_step():
    workflow = _method_workflow(lambda ctx: "", done=TerminalState(), handle=TerminalState())
    task = _make_pending_task(workflow, "foo")
    assert task.step.state_name == "work"
    assert task.step.previous.message == "foo"


async def test_smw_routes_method_to_terminal():
    workflow = _method_workflow(lambda ctx: "ok", done=TerminalState(), handle=TerminalState())
    action = await workflow.process_step(_make_pending_task(workflow, "is it ok?"))
    assert isinstance(action, NextAction)
    assert action.task.step.state_name == "done"
    assert action.task.step.previous.message == "ok"
    _roundtrip(action)

    stop = await workflow.process_step(action.task)
    assert isinstance(stop, StopAction)
    _roundtrip(stop)


async def test_smw_routes_to_pending_action_on_user_state():
    workflow = _method_workflow(
        lambda ctx: "need input",
        done=UserState(transitions=["work"], prompt="What do you need?"),
        handle=TerminalState(),
    )
    action = await workflow.process_step(_make_pending_task(workflow, "foo"))
    assert isinstance(action, PendingAction)
    assert action.prompt == "What do you need?"
    assert action.transitions == ["work"]
    assert action.task.step.previous.state_name == "work"
    assert action.task.step.previous.message == "need input"
    _roundtrip(action)


async def test_smw_routes_method_error():
    def bad(ctx: MethodContext) -> str:
        raise ValueError("bad")

    workflow = _method_workflow(bad, done=TerminalState(), handle=TerminalState())
    action = await workflow.process_step(_make_pending_task(workflow, "is it ok?"))
    assert isinstance(action, NextAction)
    assert action.task.step.state_name == "handle"
    assert action.task.step.previous.message == "bad"
    assert "ValueError: bad" in str(action.task.step.previous.exception)
    _roundtrip(action)


class ExplodingState(State, key="exploding"):
    async def execute(self, task: Task[PendingTaskStep]) -> Task:
        raise RuntimeError("boom")


async def test_smw_state_exception_stops_task():
    workflow = StateMachineWorkflow(
        name="test",
        initial_state="boom",
        states={"boom": ExplodingState(), "done": TerminalState()},
    )
    action = await workflow.process_step(_make_pending_task(workflow, "x"))
    assert isinstance(action, StopAction)
    assert "RuntimeError: boom" in str(action.task.step.exception)


async def test_smw_processing_a_user_step_pauses_it():
    # A user step is queued (rather than paused on submission) when it must wait for children.
    workflow = StateMachineWorkflow(
        name="test",
        initial_state="ask",
        states={"ask": UserState(prompt="Ok?", transitions=["done"]), "done": TerminalState()},
    )
    task = _make_pending_task(workflow, "x")
    task.step.previous.spawned_task_ids.append("child")
    assert isinstance(workflow.submitted_action(task), NextAction)
    action = await workflow.process_step(task)
    assert isinstance(action, PendingAction)
    assert (action.prompt, action.transitions) == ("Ok?", ["done"])


def test_smw_validates_initial_state():
    with pytest.raises(ValueError, match="initial_state"):
        StateMachineWorkflow(name="test", initial_state="missing", states={"done": TerminalState()})


def test_smw_validates_transition_targets():
    with pytest.raises(ValueError, match="unknown state"):
        StateMachineWorkflow(
            name="test",
            initial_state="work",
            states={"work": MethodState(fn=lambda ctx: "", to_state="nonexistent")},
        )


def test_smw_loads_from_dict_keys():
    workflow = StateMachineWorkflow.model_validate(
        {
            "name": "flow",
            "initial_state": "ask",
            "states": {"user:ask": {"transitions": ["done"]}, "terminal:done": {}},
        }
    )
    assert isinstance(workflow.states["ask"], UserState)
    assert isinstance(workflow.states["done"], TerminalState)


async def _produced_task(fake_env: FakeEnvironment) -> Task[PendingTaskStep]:
    """A task whose implement step produced an exported branch, now pending at `land`."""
    base = await fake_env.base()
    record = await fake_env.acquire(ContainerKey("t", "work", "implement"), "pi")
    git(Path(record.workdir), "checkout", "-q", "-b", "feat")
    commit_file(Path(record.workdir), "hello.py", "def hello(): return 'hello'\n")
    revision: Revision = await fake_env.export(record, "feat")
    task = Task.create("test", "add hello", base=base).map_step(lambda s: s.next_step("implement"))
    task = task.with_step(task.step.finalize("done", produced=revision).next_step("approve"))
    return task.with_step(task.step.finalize("ship it").next_step("land"))


def _land_state() -> MethodState:
    return MethodState(fn=land_latest, to_state="done", error_state="approve", environment="work")


async def test_land_latest(fake_env: FakeEnvironment, project: Path):
    task = await _produced_task(fake_env)
    with use_app_context(_app(work=fake_env)):
        result = await _land_state().execute(task)
    assert result.step.state_name == "done"
    message = result.step.previous.message
    assert message.startswith("Landed feat onto main at ")
    assert git(project, "rev-parse", "HEAD").startswith(message.rsplit(" ", 1)[1])
    assert (project / "hello.py").exists()


async def test_land_latest_routes_environment_error(fake_env: FakeEnvironment, project: Path):
    task = await _produced_task(fake_env)
    git(project, "checkout", "-q", "-b", "elsewhere")
    with use_app_context(_app(work=fake_env)):
        result = await _land_state().execute(task)
    assert result.step.state_name == "approve"
    assert "host checkout is on 'elsewhere', not 'main'" in result.step.previous.message


async def test_land_latest_refuses_a_child_task(fake_env: FakeEnvironment):
    # A child started from its parent's branch: its work goes back to the parent, not the host.
    parent_branch = Revision(source="fake-1", name="wip", id="a" * 40)
    produced = Revision(source="fake-2", name="fix", id="b" * 40)
    task = _make_task(produced=produced, base=parent_branch)
    with pytest.raises(ValueError, match="not a host branch.*parent"):
        await land_latest(MethodContext(task=task, app=None, environment=fake_env))


async def test_land_latest_without_revision():
    with pytest.raises(ValueError, match="no step has produced"):
        await land_latest(MethodContext(task=_make_task(), app=None, environment=None))

from smagentic.actions import Action, NextAction, StopAction
from smagentic.task import (
    FinalizedTaskStep,
    InitialTaskStep,
    PendingTaskStep,
    Revision,
    Task,
)

R1 = Revision(source="fake-1", name="feat", id="a" * 40, host="fake-1/feat")
R2 = Revision(source="fake-2", name="fix", id="b" * 40, host="fake-2/fix")
BASE = Revision(source="host", name="main", id="c" * 40, host="main")


def _pending(state: str = "a") -> Task[PendingTaskStep]:
    return Task.create("wf", "msg").map_step(lambda s: s.next_step(state))


def test_next_step_carries_produced_forward_as_start():
    task = _pending()
    nxt = task.step.finalize("done", produced=R1).next_step("b")
    assert nxt.start == R1
    assert nxt.previous.produced == R1


def test_next_step_carries_start_when_nothing_produced():
    task = _pending()
    task.step.start = R1
    nxt = task.step.finalize("passed").next_step("b")
    assert nxt.start == R1


def test_explicit_start_and_imports_win():
    task = _pending()
    nxt = task.step.finalize("done", produced=R1).next_step("b", start=R2, imports=[R1])
    assert nxt.start == R2
    assert nxt.imports == [R1]


def test_create_starts_from_base():
    task = Task.create("wf", "msg", base=BASE, parent_task_id="p")
    assert task.base == BASE
    assert task.parent_task_id == "p"
    assert task.step.next_step("a").start == BASE


def test_latest_produced_walks_back_past_user_steps():
    task = _pending("implement")
    task = task.with_step(task.step.finalize("impl", produced=R1).next_step("approve"))
    # A user step finalizes without producing anything.
    task = task.with_step(task.step.finalize("ok").next_step("land"))
    assert task.latest_produced() == R1
    assert task.with_step(task.step.finalize("landed")).latest_produced() == R1


def test_latest_produced_none():
    assert _pending().latest_produced() is None


def test_task_round_trips_through_json_with_revisions():
    task = Task.create("wf", "msg", base=BASE).map_step(lambda s: s.next_step("a"))
    task = task.with_step(task.step.finalize("done", produced=R1).next_step("b", imports=[R2]))
    restored = Task.model_validate_json(task.model_dump_json())
    assert restored == task
    assert isinstance(restored.step, PendingTaskStep)
    assert isinstance(restored.step.previous, FinalizedTaskStep)
    assert isinstance(restored.step.previous.previous, InitialTaskStep)

    action = NextAction(task=task)
    restored_action = Action.model_validate_json(action.model_dump_json())
    assert restored_action == action
    assert isinstance(restored_action, NextAction)

    stop = StopAction(task=task.with_step(task.step.finalize("end")))
    assert Action.model_validate_json(stop.model_dump_json()) == stop


def test_with_step_keeps_base_and_parent():
    task = Task.create("wf", "msg", base=BASE, parent_task_id="parent", context={"k": 1})
    nxt = task.with_step(task.step.next_step("a"))
    assert nxt.base == BASE
    assert nxt.parent_task_id == "parent"
    assert nxt.task_id == task.task_id
    assert nxt.context == {"k": 1}

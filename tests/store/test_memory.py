"""Store behaviour shared by every TaskStore, run against both implementations."""

from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.store import ContainerRecord, TaskStore, status_from_action
from smagentic.task import PendingTaskStep, Revision, Task

R1 = Revision(source="fake-1", name="feat", id="a" * 40, host="fake-1/feat")


def _pending(workflow_name: str = "wf") -> Task[PendingTaskStep]:
    return Task.create(workflow_name=workflow_name, message="start").map_step(
        lambda s: s.next_step("s")
    )


def _record(task_id: str, role: str = "implement", instance: str = "fake-1") -> ContainerRecord:
    return ContainerRecord(
        task_id=task_id,
        environment="work",
        role=role,
        instance=instance,
        harness="pi",
        workdir=f"/w/{instance}",
    )


async def test_update_and_get(store: TaskStore):
    task = _pending()
    action = NextAction(task=task)
    await store.update(action)
    assert await store.get(task.task_id) == action


async def test_update_overwrites(store: TaskStore):
    task = _pending()
    await store.update(NextAction(task=task))
    a2 = PendingAction(task=task, prompt="p", transitions=["done"])
    await store.update(a2)
    assert await store.get(task.task_id) == a2


async def test_get_unknown_returns_none(store: TaskStore):
    assert await store.get("no-such-id") is None


async def test_has(store: TaskStore):
    task = _pending()
    assert not await store.has(task.task_id)
    await store.update(NextAction(task=task))
    assert await store.has(task.task_id)


async def test_list_all(store: TaskStore):
    s1 = _pending()
    s2 = _pending().map_step(lambda s: s.finalize("done"))
    await store.update(NextAction(task=s1))
    await store.update(StopAction(task=s2))
    assert {a.task.task_id for a in await store.list_all()} == {s1.task_id, s2.task_id}


async def test_resolve_spawns(store: TaskStore):
    c1, c2 = _pending("child"), _pending("child")
    await store.update(NextAction(task=c1))
    await store.update(StopAction(task=c2.map_step(lambda s: s.finalize("ok"))))
    assert await store.resolve_spawns([c1.task_id, c2.task_id]) is None
    assert await store.resolve_spawns(["unknown"]) is None

    await store.update(StopAction(task=c1.map_step(lambda s: s.finalize("made", produced=R1))))
    results = await store.resolve_spawns([c1.task_id, c2.task_id])
    assert results is not None
    assert results[c1.task_id].produced == R1
    assert results[c1.task_id].last_message == "made"
    assert results[c1.task_id].status == "success"
    assert results[c2.task_id].produced is None


async def test_put_container_upserts(store: TaskStore):
    await store.put_container(_record("t1"))
    assert await store.get_container("t1", "work", "implement") == _record("t1")
    replacement = _record("t1", instance="fake-2")
    await store.put_container(replacement)
    assert await store.get_container("t1", "work", "implement") == replacement
    assert await store.containers("t1") == [replacement]
    assert await store.get_container("t1", "work", "review") is None


async def test_delete_containers_only_that_task(store: TaskStore):
    await store.put_container(_record("t1"))
    await store.put_container(_record("t1", role="review", instance="fake-2"))
    await store.put_container(_record("t2", instance="fake-3"))
    assert len(await store.containers("t1")) == 2
    await store.delete_containers("t1")
    assert await store.containers("t1") == []
    assert await store.containers("t2") == [_record("t2", instance="fake-3")]


def test_status_from_action():
    task = _pending()
    assert status_from_action(NextAction(task=task)) == "running"
    assert (
        status_from_action(PendingAction(task=task, prompt="x", transitions=[])) == "pending_input"
    )
    assert (
        status_from_action(StopAction(task=task.map_step(lambda s: s.finalize("ok")))) == "success"
    )
    try:
        raise ValueError("boom")
    except ValueError as exc:
        failed = task.step.finalize("err", exception=exc)
    assert status_from_action(StopAction(task=task.with_step(failed))) == "error"

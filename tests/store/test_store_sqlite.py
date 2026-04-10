import pytest

from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.store import SqliteTaskStore
from smagentic.task import PendingTaskStep, Task


def _pending(workflow_name: str = "wf") -> Task[PendingTaskStep]:
    return Task.create(workflow_name=workflow_name, message="start").map_step(
        lambda s: s.next_step("s")
    )


@pytest.fixture
async def store(tmp_path):
    async with SqliteTaskStore(tmp_path / "test.db") as s:
        yield s


async def test_sqlite_store_update_and_get(store: SqliteTaskStore):
    task = _pending()
    action = NextAction(task=task)
    await store.update(action)
    result = await store.get(task.task_id)
    assert result == action


async def test_sqlite_store_update_overwrites(store: SqliteTaskStore):
    task = _pending()
    await store.update(NextAction(task=task))
    a2 = PendingAction(task=task, prompt="p", transitions=["done"])
    await store.update(a2)
    result = await store.get(task.task_id)
    assert result == a2


async def test_sqlite_store_get_unknown_returns_none(store: SqliteTaskStore):
    assert await store.get("no-such-id") is None


async def test_sqlite_store_has(store: SqliteTaskStore):
    task = _pending()
    assert not await store.has(task.task_id)
    await store.update(NextAction(task=task))
    assert await store.has(task.task_id)


async def test_sqlite_store_list_all(store: SqliteTaskStore):
    s1 = _pending()
    s2 = _pending().map_step(lambda s: s.finalize("done"))
    await store.update(NextAction(task=s1))
    await store.update(StopAction(task=s2))
    actions = await store.list_all()
    ids = {a.task.task_id for a in actions}
    assert ids == {s1.task_id, s2.task_id}


async def test_sqlite_store_migrations_idempotent(tmp_path):
    db_path = tmp_path / "idempotent.db"
    task = _pending().map_step(lambda s: s.finalize("done"))
    action = StopAction(task=task)
    async with SqliteTaskStore(db_path) as s1:
        await s1.update(action)

    async with SqliteTaskStore(db_path) as s2:
        result = await s2.get(task.task_id)
    assert result == action

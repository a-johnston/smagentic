# tests/test_store_sqlite.py
import pytest

from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.store_sqlite import SqliteTaskStore
from smagentic.task import InitialTaskStep, PendingTaskStep


def _pending(workflow_name: str = "wf") -> PendingTaskStep:
    return InitialTaskStep.create(workflow_name=workflow_name, message="start").next_task("s")


@pytest.fixture
async def store(tmp_path):
    s = SqliteTaskStore(tmp_path / "test.db")
    await s.open()
    yield s
    await s.close()


async def test_sqlite_store_update_and_get(store: SqliteTaskStore):
    step = _pending()
    action = NextAction(task=step)
    await store.update(action)
    result = await store.get(step.task_id)
    assert result is not None
    assert result.task.task_id == step.task_id
    assert isinstance(result, NextAction)


async def test_sqlite_store_update_overwrites(store: SqliteTaskStore):
    step = _pending()
    await store.update(NextAction(task=step))
    a2 = PendingAction(task=step, prompt="p", transitions=["done"])
    await store.update(a2)
    result = await store.get(step.task_id)
    assert isinstance(result, PendingAction)
    assert result.prompt == "p"


async def test_sqlite_store_get_unknown_returns_none(store: SqliteTaskStore):
    assert await store.get("no-such-id") is None


async def test_sqlite_store_has(store: SqliteTaskStore):
    step = _pending()
    assert not await store.has(step.task_id)
    await store.update(NextAction(task=step))
    assert await store.has(step.task_id)


async def test_sqlite_store_list_all(store: SqliteTaskStore):
    s1, s2 = _pending(), _pending()
    await store.update(NextAction(task=s1))
    await store.update(NextAction(task=s2))
    actions = await store.list_all()
    ids = {a.task.task_id for a in actions}
    assert ids == {s1.task_id, s2.task_id}


async def test_sqlite_store_stop_action_roundtrip(store: SqliteTaskStore):
    step = _pending()
    finalized = step.finalize("done")
    action = StopAction(task=finalized)
    await store.update(action)
    result = await store.get(step.task_id)
    assert isinstance(result, StopAction)
    assert result.task.message == "done"
    assert result.task.previous.task_id == step.task_id


async def test_sqlite_store_migrations_idempotent(tmp_path):
    """Opening the same DB twice should not fail or duplicate schema."""
    db_path = tmp_path / "idempotent.db"
    s1 = SqliteTaskStore(db_path)
    await s1.open()
    step = _pending()
    await s1.update(NextAction(task=step))
    await s1.close()

    s2 = SqliteTaskStore(db_path)
    await s2.open()
    result = await s2.get(step.task_id)
    assert result is not None
    assert result.task.task_id == step.task_id
    await s2.close()

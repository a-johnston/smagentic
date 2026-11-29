import aiosqlite

from smagentic.actions import StopAction
from smagentic.store import ContainerRecord, SqliteTaskStore
from smagentic.store.sqlite import _MIGRATIONS
from smagentic.task import Task


async def test_reopening_keeps_records(tmp_path):
    db_path = tmp_path / "persist.db"
    task = Task.create("wf", "start").map_step(lambda s: s.next_step("s").finalize("done"))
    action = StopAction(task=task)
    record = ContainerRecord(
        task_id=task.task_id,
        environment="work",
        role="r",
        instance="i",
        harness="h",
        workdir="/w",
    )
    async with SqliteTaskStore(db_path) as s1:
        await s1.update(action)
        await s1.put_container(record)

    async with SqliteTaskStore(db_path) as s2:
        assert await s2.get(task.task_id) == action
        assert await s2.containers(task.task_id) == [record]


async def test_migration_runs_once(tmp_path):
    db_path = tmp_path / "once.db"
    async with SqliteTaskStore(db_path):
        pass
    # Re-running v1 would fail on CREATE TABLE; opening again must not.
    async with SqliteTaskStore(db_path):
        pass
    async with aiosqlite.connect(db_path) as conn:
        cur = await conn.execute("SELECT version FROM _schema_version")
        rows = await cur.fetchall()
    assert rows == [(_MIGRATIONS[-1][0],)]

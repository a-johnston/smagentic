import json
from pathlib import Path
from typing import Any, Self

import aiosqlite

from smagentic.actions import Action
from smagentic.store.store import ContainerRecord, TaskStore, status_from_action

# Each entry is (version, sql script). Migrations are applied in order when version > current.
# Add new entries here for future schema changes — never modify existing ones.
_MIGRATIONS: list[tuple[int, str]] = [
    (
        1,
        """
        CREATE TABLE tasks (
            task_id       TEXT PRIMARY KEY,
            workflow_name TEXT NOT NULL,
            status        TEXT NOT NULL,
            action_json   TEXT NOT NULL
        );
        CREATE TABLE containers (
            task_id     TEXT NOT NULL,
            environment TEXT NOT NULL,
            role        TEXT NOT NULL,
            instance    TEXT NOT NULL,
            harness     TEXT NOT NULL,
            workdir     TEXT NOT NULL,
            PRIMARY KEY (task_id, environment, role)
        );
        """,
    ),
]


async def _run_migrations(conn: aiosqlite.Connection) -> None:
    await conn.execute(
        "CREATE TABLE IF NOT EXISTS _schema_version (version INTEGER NOT NULL DEFAULT 0)"
    )
    async with conn.execute("SELECT COUNT(*) FROM _schema_version") as cur:
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError("_schema_version table returned no rows")
        (count,) = row
    if count == 0:
        await conn.execute("INSERT INTO _schema_version (version) VALUES (0)")
    await conn.commit()

    async with conn.execute("SELECT version FROM _schema_version") as cur:
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError("_schema_version table returned no version")
        (current,) = row

    for version, sql in _MIGRATIONS:
        if version > current:
            await conn.executescript(
                f"BEGIN;\n{sql}\nUPDATE _schema_version SET version = {int(version)};\nCOMMIT;"
            )


_CONTAINER_COLUMNS = "task_id, environment, role, instance, harness, workdir"


def _record(row: Any) -> ContainerRecord:
    return ContainerRecord(**dict(zip(_CONTAINER_COLUMNS.split(", "), row, strict=True)))


class SqliteTaskStore(TaskStore):
    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> Self:
        await self.open()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.close()

    async def open(self) -> None:
        self._conn = await aiosqlite.connect(self._db_path)
        await _run_migrations(self._conn)

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    def _conn_or_raise(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("SqliteTaskStore is not open — call await store.open() first")
        return self._conn

    async def update(self, action: Action) -> None:
        conn = self._conn_or_raise()
        await conn.execute(
            """
            INSERT INTO tasks (task_id, workflow_name, status, action_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(task_id) DO UPDATE SET
                workflow_name = excluded.workflow_name,
                status        = excluded.status,
                action_json   = excluded.action_json
            """,
            (
                action.task.task_id,
                action.task.workflow_name,
                status_from_action(action),
                action.model_dump_json(),
            ),
        )
        await conn.commit()

    async def get(self, task_id: str) -> Action | None:
        conn = self._conn_or_raise()
        async with conn.execute(
            "SELECT action_json FROM tasks WHERE task_id = ?", (task_id,)
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        return Action.model_validate(json.loads(row[0]))

    async def list_all(self) -> list[Action]:
        conn = self._conn_or_raise()
        async with conn.execute("SELECT action_json FROM tasks") as cur:
            rows = await cur.fetchall()
        return [Action.model_validate(json.loads(row[0])) for row in rows]

    async def has(self, task_id: str) -> bool:
        conn = self._conn_or_raise()
        async with conn.execute("SELECT 1 FROM tasks WHERE task_id = ?", (task_id,)) as cur:
            return await cur.fetchone() is not None

    async def put_container(self, record: ContainerRecord) -> None:
        conn = self._conn_or_raise()
        await conn.execute(
            f"""
            INSERT INTO containers ({_CONTAINER_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(task_id, environment, role) DO UPDATE SET
                instance = excluded.instance,
                harness  = excluded.harness,
                workdir  = excluded.workdir
            """,
            (
                record.task_id,
                record.environment,
                record.role,
                record.instance,
                record.harness,
                record.workdir,
            ),
        )
        await conn.commit()

    async def get_container(
        self, task_id: str, environment: str, role: str
    ) -> ContainerRecord | None:
        conn = self._conn_or_raise()
        async with conn.execute(
            f"SELECT {_CONTAINER_COLUMNS} FROM containers"
            " WHERE task_id = ? AND environment = ? AND role = ?",
            (task_id, environment, role),
        ) as cur:
            row = await cur.fetchone()
        return _record(row) if row else None

    async def containers(self, task_id: str) -> list[ContainerRecord]:
        conn = self._conn_or_raise()
        async with conn.execute(
            f"SELECT {_CONTAINER_COLUMNS} FROM containers WHERE task_id = ?"
            " ORDER BY environment, role",
            (task_id,),
        ) as cur:
            rows = await cur.fetchall()
        return [_record(row) for row in rows]

    async def delete_containers(self, task_id: str) -> None:
        conn = self._conn_or_raise()
        await conn.execute("DELETE FROM containers WHERE task_id = ?", (task_id,))
        await conn.commit()

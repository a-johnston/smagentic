import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from smagentic.config import Config
from smagentic.runner import Runner
from smagentic.server.routes import AppState
from smagentic.store import MemoryTaskStore, TaskStore

log = logging.getLogger(__name__)


async def _collect_results(runner: Runner, store: TaskStore) -> None:
    async for action in runner.actions():
        try:
            await store.update(action)
        except Exception:
            log.exception("Error updating store for task %s", action.task.task_id)


def create_app(config_paths: list[Path], db_path: Path | None = None) -> FastAPI:
    configs = [Config.load(p) for p in config_paths]

    workflows: dict[str, Any] = {}
    for config in configs:
        for workflow in config.workflows.values():
            if workflow.name in workflows:
                raise ValueError(
                    f"Duplicate workflow name {workflow.name!r} found across config files"
                )
            workflows[workflow.name] = workflow

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        sqlite_store = None
        if db_path is not None:
            from smagentic.store_sqlite import SqliteTaskStore  # noqa: PLC0415

            sqlite_store = SqliteTaskStore(db_path)
            await sqlite_store.open()
            store: TaskStore = sqlite_store
        else:
            store = MemoryTaskStore()
        runner = Runner()
        runner.start(*workflows.values())
        collector = asyncio.create_task(_collect_results(runner, store))
        AppState(runner=runner, store=store, workflows=workflows).set_for_app(app)
        yield
        collector.cancel()
        await runner.stop()
        if sqlite_store is not None:
            await sqlite_store.close()

    app = FastAPI(title="smagentic", lifespan=lifespan)

    from smagentic.server import routes  # noqa: PLC0415

    app.include_router(routes.router)

    return app

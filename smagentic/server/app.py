import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from smagentic.actions import NextAction
from smagentic.config import Config
from smagentic.runner import Runner
from smagentic.server import routes
from smagentic.server.routes import AppState
from smagentic.store import MemoryTaskStore, SqliteTaskStore, TaskStore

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
                msg = f"Duplicate workflow name {workflow.name!r} found across config files"
                raise ValueError(msg)
            workflows[workflow.name] = workflow

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store: TaskStore = SqliteTaskStore(db_path) if db_path is not None else MemoryTaskStore()
        runner = Runner()
        async with store, runner.start(*workflows.values()):
            for action in await store.list_all():
                if isinstance(action, NextAction):
                    await runner.queue.put(action.task)
            collector = asyncio.create_task(_collect_results(runner, store))
            AppState(runner=runner, store=store, workflows=workflows).set_for_app(app)
            yield
            collector.cancel()

    app = FastAPI(title="smagentic", lifespan=lifespan)
    app.include_router(routes.router)
    return app

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from smagentic.actions import NextAction
from smagentic.config import Config
from smagentic.context import AppContext, use_app_context
from smagentic.mcp import McpToolbox
from smagentic.runner import Runner
from smagentic.server import routes
from smagentic.store import MemoryTaskStore, SqliteTaskStore, TaskStore
from smagentic.toolboxes import Toolbox

log = logging.getLogger(__name__)


async def _collect_results(runner: Runner, store: TaskStore) -> None:
    async for action in runner.actions():
        try:
            await store.update(action)
        except Exception:
            log.exception("Error updating store for task %s", action.task.task_id)


async def _close_toolboxes(toolboxes: dict[str, Toolbox]) -> None:
    for tb in toolboxes.values():
        if isinstance(tb, McpToolbox):
            try:
                await tb.close()
            except Exception:
                log.exception("Error closing toolbox '%s'", tb.name)


def create_app(config_paths: list[Path], db_path: Path | None = None) -> FastAPI:
    configs = [Config.load(p) for p in config_paths]

    workflows: dict[str, Any] = {}
    toolboxes: dict[str, Toolbox] = {}
    for config in configs:
        for workflow in config.workflows.values():
            if workflow.name in workflows:
                msg = f"Duplicate workflow name {workflow.name!r} found across config files"
                raise ValueError(msg)
            workflows[workflow.name] = workflow
        toolboxes.update(config.toolboxes)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        store: TaskStore = SqliteTaskStore(db_path) if db_path is not None else MemoryTaskStore()
        runner = Runner()
        ctx = AppContext(
            store=store,
            runner=runner,
            workflows=workflows,
            toolboxes=toolboxes,
        )
        with use_app_context(ctx):
            try:
                async with store, runner.start():
                    for action in await store.list_all():
                        if isinstance(action, NextAction):
                            await runner.queue.put(action.task)
                    collector = asyncio.create_task(_collect_results(runner, store))
                    yield
                    collector.cancel()
            finally:
                await _close_toolboxes(toolboxes)

    app = FastAPI(title="smagentic", lifespan=lifespan)
    app.include_router(routes.router)
    return app

import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI

from smagentic.actions import NextAction
from smagentic.agents import AgentSpec
from smagentic.config import Config
from smagentic.context import AppContext, use_app_context
from smagentic.environments import Environment
from smagentic.nodes import Nodes
from smagentic.runner import Runner
from smagentic.store import MemoryTaskStore, SqliteTaskStore, TaskStore
from smagentic.workflows import Workflow

log = logging.getLogger(__name__)


def _merge[T](kind: str, into: dict[str, T], items: dict[str, T]) -> None:
    for name, item in items.items():
        if name in into and into[name] != item:
            raise ValueError(f"Duplicate {kind} name {name!r} found across config files")
        into[name] = item


def load_configs(config_paths: list[Path]) -> Config:
    """Load and combine config files, then check the references across all of them."""
    workflows: dict[str, Workflow] = {}
    agents: dict[str, AgentSpec] = {}
    environments: dict[str, Environment] = {}
    for path in config_paths:
        config = Config.load(path)
        for workflow in config.workflows.values():
            if workflow.name in workflows:
                raise ValueError(
                    f"Duplicate workflow name {workflow.name!r} found across config files"
                )
            workflows[workflow.name] = workflow
        _merge("agent", agents, config.agents)
        _merge("environment", environments, config.environments)
    combined = Config.model_construct(agents=agents, environments=environments, workflows=workflows)
    combined.validate_references()
    return combined


def create_app(
    config_paths: list[Path], db_path: Path | None = None, num_workers: int = 1
) -> FastAPI:
    """The daemon. `num_workers` steps run at once, across tasks and spawned children."""
    if num_workers < 1:
        raise ValueError("num_workers must be at least 1")
    from smagentic.server import routes

    config = load_configs(config_paths)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
        store: TaskStore = SqliteTaskStore(db_path) if db_path is not None else MemoryTaskStore()
        async with store:
            nodes = Nodes(store, config.environments)
            runner = Runner(num_workers=num_workers)
            app_ctx = AppContext.create(
                *config.workflows.values(),
                runner=runner,
                store=store,
                agents=config.agents,
                environments=config.environments,
                nodes=nodes,
            )
            try:
                with use_app_context(app_ctx):
                    runner.start()
                    try:
                        for action in await store.list_all():
                            if isinstance(action, NextAction):
                                log.info("Resuming task %s", action.task.task_id)
                                await runner.resume(action.task)
                        yield
                    finally:
                        await runner.stop(cancel=True)
            finally:
                # Sessions end with the daemon; containers stay for the next one.
                await nodes.close()

    app = FastAPI(title="smagentic", lifespan=lifespan)
    app.include_router(routes.router)
    return app

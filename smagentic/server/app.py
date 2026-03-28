import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from smagentic.actions import PendingAction, StopAction, TaskResult
from smagentic.config import Config
from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.task import TaskStatus

log = logging.getLogger(__name__)


class TaskRegistry:
    """In-memory registry tracking task status for all tasks submitted to the server."""

    def __init__(self) -> None:
        self._tasks: dict[str, dict[str, Any]] = {}

    def register(self, task_id: str, workflow_name: str, step: int) -> None:
        self._tasks[task_id] = {
            "task_id": task_id,
            "workflow_name": workflow_name,
            "status": "running",
            "step": step,
            "result": None,
        }

    def update(self, result: TaskResult) -> None:
        entry = self._tasks.get(result.task_id)
        if entry is None:
            return
        status_map = {
            TaskStatus.SUCCESS: "success",
            TaskStatus.ERROR: "error",
            TaskStatus.PENDING_INPUT: "pending_input",
        }
        entry["status"] = status_map[result.status]
        if isinstance(result.last_action, (PendingAction, StopAction)):
            entry["step"] = result.last_action.task.step
        entry["result"] = result

    def get(self, task_id: str) -> dict[str, Any] | None:
        return self._tasks.get(task_id)

    def list_all(self) -> list[dict[str, Any]]:
        return list(self._tasks.values())

    def has(self, task_id: str) -> bool:
        return task_id in self._tasks


async def _collect_results(runner: Runner, registry: TaskRegistry) -> None:
    while True:
        result = await runner._results.get()
        try:
            registry.update(result)
        except Exception:
            log.exception("Error updating registry for task %s", result.task_id)


def create_app(config_paths: list[Path], store_dir: Path | None = None) -> FastAPI:
    configs = [Config.load(p) for p in config_paths]

    # Build unified workflow map, enforcing name uniqueness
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
        store = TaskStore(directory=store_dir)
        runner = Runner()
        registry = TaskRegistry()
        runner.start(*workflows.values(), store=store, collect_results=False)
        collector = asyncio.create_task(_collect_results(runner, registry))
        app.state.runner = runner
        app.state.registry = registry
        app.state.workflows = workflows
        app.state.store = store
        yield
        collector.cancel()
        await runner.stop()

    app = FastAPI(title="smagentic", lifespan=lifespan)

    from smagentic.server import routes  # noqa: PLC0415

    app.include_router(routes.router)

    return app

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

from smagentic.context import AppContext
from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.workflows import Workflow


@asynccontextmanager
async def runner_in_context(
    *workflows: Workflow,
    runner: Runner | None = None,
    store: TaskStore | None = None,
    **kwargs: Any,
) -> AsyncGenerator[AppContext]:
    app_ctx = AppContext.create(*workflows, runner=runner, store=store, **kwargs)
    async with app_ctx.runner.start(app_ctx):
        yield app_ctx

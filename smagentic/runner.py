import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any, Self

from pydantic import Field, PrivateAttr

from smagentic.actions import Action, NextAction, StopAction
from smagentic.magic import MagicModel
from smagentic.queue import MemoryStateQueue, StateQueue
from smagentic.task import InitialTaskStep, PendingTaskStep
from smagentic.workflows import Workflow

log = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        workflows: dict[str, Workflow],
        queue: StateQueue,
        results: asyncio.Queue[Action],
    ):
        self.workflows = workflows
        self.queue = queue
        self.results = results

    async def run(self) -> None:
        while True:
            task = await self.queue.get()
            if task is None:
                break
            try:
                await self._process(task)
            except BaseException:
                log.exception("Unhandled error processing task %s", task.short_id())
            finally:
                await self.queue.mark_done(task)

    async def _process(self, task: PendingTaskStep) -> None:
        try:
            workflow = self.workflows[task.workflow_name]
        except KeyError as exc:
            msg = f"[{task.short_id()}] Unknown workflow '{task.workflow_name}'"
            log.error(msg)
            finalized = task.finalize(msg, exception=exc)
            await self.results.put(StopAction(task=finalized))
            return

        action = await workflow.process_step(task)
        await self.results.put(action)
        if isinstance(action, NextAction):
            await self.queue.put(action.task)


class Runner(MagicModel):
    num_workers: int = Field(default=1)
    queue: StateQueue = Field(default_factory=MemoryStateQueue)

    _worker_tasks: list[asyncio.Task[None]] = PrivateAttr(default_factory=list)
    _pending: dict[str, asyncio.Future[Action]] = PrivateAttr(default_factory=dict)
    _results: asyncio.Queue[Action] = PrivateAttr(default_factory=asyncio.Queue)
    _broadcast: asyncio.Queue[Action] = PrivateAttr(default_factory=asyncio.Queue)
    _collector_task: asyncio.Task[None] | None = PrivateAttr(default=None)

    async def __aenter__(self) -> Runner:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    @property
    def started(self) -> bool:
        return len(self._worker_tasks) > 0

    def start(self, *workflows: Workflow) -> Self:
        workflow_map = {workflow.name: workflow for workflow in workflows}
        if self.started:
            return self
        for _ in range(self.num_workers):
            worker = Worker(
                workflows=workflow_map,
                queue=self.queue,
                results=self._results,
            )
            self._worker_tasks.append(asyncio.create_task(worker.run()))
        self._collector_task = asyncio.create_task(self._collect_results())
        return self

    async def stop(self) -> None:
        await self.queue.shutdown()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        if self._collector_task:
            self._collector_task.cancel()
        self._worker_tasks.clear()

    async def _collect_results(self) -> None:
        while True:
            action = await self._results.get()
            await self._broadcast.put(action)
            if not isinstance(action, NextAction):
                task_id = action.task.task_id
                future = self._pending.pop(task_id, None)
                if future is not None and not future.done():
                    future.set_result(action)

    async def actions(self) -> AsyncGenerator[Action]:
        """Yield every action emitted by workers. Separate from the internal future-resolution loop.

        Does not self-terminate — callers must break out of the loop when done.
        After Runner.stop(), this generator will hang if iterated further.
        """
        while True:
            yield await self._broadcast.get()

    async def submit(self, task: PendingTaskStep) -> asyncio.Future[Action]:
        if not self.started:
            raise ValueError("Runner not started")
        future: asyncio.Future[Action] = asyncio.get_running_loop().create_future()
        self._pending[task.task_id] = future
        await self.queue.put(task)
        return future

    async def run(
        self, workflow: Workflow, message: str, context: dict[str, Any] | None = None
    ) -> Action:
        async with self.start(workflow):
            initial = InitialTaskStep.create(
                workflow_name=workflow.name, message=message, context=context
            )
            task = workflow.process_initial_step(initial)
            future = await self.submit(task)
            return await future

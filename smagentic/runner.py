import asyncio
import logging
from typing import Any, Self

from pydantic import Field, PrivateAttr

from smagentic.actions import NextAction, PendingAction, StopAction, TaskResult
from smagentic.magic import MagicModel
from smagentic.queue import MemoryStateQueue, PendingTaskStep, StateQueue
from smagentic.store import TaskStore
from smagentic.task import InitialTaskStep
from smagentic.workflows import Workflow

log = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        workflows: dict[str, Workflow],
        queue: StateQueue,
        results: asyncio.Queue[TaskResult],
        store: TaskStore,
    ):
        self.workflows = workflows
        self.queue = queue
        self.results = results
        self.store = store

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
            await self.results.put(StopAction(task=finalized).into_result())
            return

        action = await workflow.process_step(task)
        if isinstance(action, NextAction):
            await self.queue.put(action.task)
        elif isinstance(action, PendingAction):
            log.info("[%s] paused at state '%s'", task.short_id(), task.state_name)
            self.store.save(action)
            await self.results.put(action.into_result())
        elif isinstance(action, StopAction):
            log.info("[%s] task complete (%d steps)", task.short_id(), task.step)
            await self.results.put(action.into_result())


class Runner(MagicModel):
    num_workers: int = Field(default=1)
    queue: StateQueue = Field(default_factory=MemoryStateQueue)

    _worker_tasks: list[asyncio.Task[None]] = PrivateAttr(default_factory=list)
    _pending: dict[str, asyncio.Future[TaskResult]] = PrivateAttr(default_factory=dict)
    _results: asyncio.Queue[TaskResult] = PrivateAttr(default_factory=asyncio.Queue)
    _collector_task: asyncio.Task[None] | None = PrivateAttr(default=None)

    async def __aenter__(self) -> Runner:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    @property
    def started(self) -> bool:
        return len(self._worker_tasks) > 0

    def start(
        self,
        *workflows: Workflow,
        store: TaskStore | None = None,
        collect_results: bool = True,
    ) -> Self:
        _store = store or TaskStore()
        workflow_map = {workflow.name: workflow for workflow in workflows}
        if self.started:
            return self
        for _ in range(self.num_workers):
            worker = Worker(
                workflows=workflow_map,
                queue=self.queue,
                results=self._results,
                store=_store,
            )
            self._worker_tasks.append(asyncio.create_task(worker.run()))
        if collect_results:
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
            result = await self._results.get()
            future = self._pending.pop(result.task_id, None)
            if future is not None and not future.done():
                future.set_result(result)

    async def submit(self, task: PendingTaskStep) -> asyncio.Future[TaskResult]:
        if not self.started:
            raise ValueError("Runner not started")
        future: asyncio.Future[TaskResult] = asyncio.get_running_loop().create_future()
        self._pending[task.task_id] = future
        await self.queue.put(task)
        return future

    async def run(
        self, workflow: Workflow, message: str, context: dict[str, Any] | None = None
    ) -> TaskResult:
        async with self.start(workflow):
            initial = InitialTaskStep.create(
                workflow_name=workflow.name, message=message, context=context
            )
            task = workflow.process_initial_step(initial)
            future = await self.submit(task)
            return await future

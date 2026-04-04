import asyncio
import logging
from collections.abc import AsyncGenerator
from typing import Any, Self, overload

from pydantic import Field, PrivateAttr

from smagentic.actions import Action, AnyAction, NextAction, StopAction
from smagentic.context import RunnerContext, reset_runner_context, use_runner_context
from smagentic.magic import MagicModel
from smagentic.queue import MemoryStateQueue, StateQueue
from smagentic.store.store import MemoryTaskStore, TaskStore
from smagentic.task import InitialTaskStep, PendingTaskStep
from smagentic.workflows import Workflow

log = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        workflows: dict[str, Workflow],
        queue: StateQueue,
        results: asyncio.Queue[Action | None],
        store: TaskStore,
        blocked: dict[str, PendingTaskStep],
    ):
        self.workflows = workflows
        self.queue = queue
        self.results = results
        self.store = store
        self.blocked = blocked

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
        token = use_runner_context(RunnerContext(workflows=self.workflows))
        try:
            await self._process_inner(task)
        finally:
            reset_runner_context(token)

    async def _process_inner(self, task: PendingTaskStep) -> None:
        # Check if this task is waiting on spawned sub-workflows
        if task.spawned_task_ids:
            resolved = await self.store.resolve_spawns(task.spawned_task_ids)
            if resolved is None:
                self.blocked[task.task_id] = task
                return
            # All spawns complete — store results in context and clear the IDs
            task.context["__spawn_results__"] = {
                tid: result.model_dump() for tid, result in resolved.items()
            }
            task.spawned_task_ids = []

        try:
            workflow = self.workflows[task.workflow_name]
        except KeyError as exc:
            msg = f"[{task.short_id()}] Unknown workflow '{task.workflow_name}'"
            log.error(msg)
            finalized = task.finalize(msg, exception=exc)
            await self.results.put(StopAction(task=finalized))
            return

        action = await workflow.process_step(task)
        await self.store.update(action)
        await self.results.put(action)
        if isinstance(action, NextAction):
            # Queue spawned sub-workflow steps
            for spawned in action.spawned_steps:
                await self.queue.put(spawned)
            await self.queue.put(action.task)


class Runner(MagicModel):
    num_workers: int = Field(default=1)
    queue: StateQueue = Field(default_factory=MemoryStateQueue)
    store: TaskStore = Field(default_factory=MemoryTaskStore)

    _worker_tasks: list[asyncio.Task[None]] = PrivateAttr(default_factory=list)
    _pending: dict[str, asyncio.Future[Action]] = PrivateAttr(default_factory=dict)
    _results: asyncio.Queue[Action | None] = PrivateAttr(default_factory=asyncio.Queue)
    _listeners: list[asyncio.Queue[Action | None]] = PrivateAttr(default_factory=list)
    _collector_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _blocked: dict[str, PendingTaskStep] = PrivateAttr(default_factory=dict)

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
                store=self.store,
                blocked=self._blocked,
            )
            self._worker_tasks.append(asyncio.create_task(worker.run()))
        self._collector_task = asyncio.create_task(self._collect_results())
        return self

    async def stop(self) -> None:
        await self.queue.shutdown()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        await self._results.put(None)
        if self._collector_task:
            await self._collector_task
            self._collector_task = None
        self._worker_tasks.clear()

    async def _collect_results(self) -> None:
        while True:
            action = await self._results.get()
            for q in list(self._listeners):
                await q.put(action)
            if action is None:
                return
            # When a workflow completes, re-queue any blocked tasks that might be unblocked
            if isinstance(action, StopAction):
                completed_id = action.task.task_id
                to_requeue: list[str] = []
                for blocked_id, blocked_task in self._blocked.items():
                    if completed_id in blocked_task.spawned_task_ids:
                        to_requeue.append(blocked_id)
                for blocked_id in to_requeue:
                    task = self._blocked.pop(blocked_id)
                    await self.queue.put(task)

            if not isinstance(action, NextAction):
                task_id = action.task.task_id
                future = self._pending.pop(task_id, None)
                if future is not None and not future.done():
                    future.set_result(action)

    @overload
    def actions(self) -> AsyncGenerator[AnyAction]: ...

    @overload
    def actions[T: Action](self, cls: type[T]) -> AsyncGenerator[T]: ...

    @overload
    def actions[U: Action, V: Action](
        self, cls: tuple[type[U], type[V]]
    ) -> AsyncGenerator[U | V]: ...

    def actions(self, cls: Any = Action) -> AsyncGenerator[Any]:
        """Yield every action emitted by workers.

        Multiple callers may call actions() concurrently — each receives its own independent stream.
        The generator terminates automatically when the runner stops.
        """
        q: asyncio.Queue[Action | None] = asyncio.Queue()
        self._listeners.append(q)

        async def _gen() -> AsyncGenerator[Action]:
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    if isinstance(item, cls):
                        yield item
            finally:
                self._listeners.remove(q)

        return _gen()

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

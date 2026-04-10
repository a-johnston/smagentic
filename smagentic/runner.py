import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import ExitStack
from typing import Any, Self, overload

from pydantic import Field, PrivateAttr

from smagentic.actions import Action, AnyAction, NextAction, StopAction
from smagentic.context import (
    AppContext,
    get_app_context,
    try_get_app_context,
    use_app_context,
)
from smagentic.magic import MagicModel
from smagentic.queue import MemoryStateQueue, StateQueue
from smagentic.task import PendingTaskStep, Task
from smagentic.workflows import Workflow

log = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        queue: StateQueue,
        results: asyncio.Queue[Action | None],
        blocked: dict[str, Task[PendingTaskStep]],
    ):
        self.queue = queue
        self.results = results
        self.blocked = blocked

    async def run(self) -> None:
        while True:
            task = await self.queue.get()
            if task is None:
                break
            try:
                await self._process(task)
            except BaseException:
                log.exception("Unhandled error processing task %s", task.task_id)
            finally:
                await self.queue.mark_done(task)

    async def _process(self, task: Task[PendingTaskStep]) -> None:
        app_ctx = get_app_context()

        if task.step.dependencies:
            if not app_ctx.store:
                log.warning(
                    "Task step %s blocked on spawned tasks but no store is configured", task.task_id
                )
                resolved = None
            else:
                resolved = await app_ctx.store.resolve_spawns(task.step.dependencies)
            if resolved is None:
                self.blocked[task.task_id] = task
                return
            task.context["__spawn_results__"] = {
                tid: result.model_dump() for tid, result in resolved.items()
            }

        try:
            workflow = app_ctx.workflows[task.workflow_name]
        except KeyError as exc:
            msg = f"[{task.task_id}] Unknown workflow '{task.workflow_name}'"
            log.error(msg)
            finalized_step = task.step.finalize(msg, exception=exc)
            await self.results.put(StopAction(task=task.with_step(finalized_step)))
            return

        action = await workflow.process_step(task)
        if app_ctx.store is not None:
            await app_ctx.store.update(action)
        await self.results.put(action)
        if isinstance(action, NextAction):
            await self.queue.put(action.task)


class Runner(MagicModel):
    num_workers: int = Field(default=1)
    queue: StateQueue = Field(default_factory=MemoryStateQueue)

    _worker_tasks: list[asyncio.Task[None]] = PrivateAttr(default_factory=list)
    _pending: dict[str, asyncio.Future[Action]] = PrivateAttr(default_factory=dict)
    _action_queue: asyncio.Queue[Action | None] = PrivateAttr(default_factory=asyncio.Queue)
    _listeners: list[asyncio.Queue[Action | None]] = PrivateAttr(default_factory=list)
    _collector_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _blocked: dict[str, Task[PendingTaskStep]] = PrivateAttr(default_factory=dict)
    _exit_stack: ExitStack = PrivateAttr(default_factory=ExitStack)

    async def __aenter__(self) -> Runner:
        return self.start()  # No-op if start was already called

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    @property
    def started(self) -> bool:
        return len(self._worker_tasks) > 0

    def start(self, app_context: AppContext | None = None) -> Self:
        if self.started:
            if app_context:
                log.warning("Runner is already started: ignoring provided app_context")
            return self
        if app_context:
            self._exit_stack.enter_context(use_app_context(app_context))
        app_context = get_app_context()
        for _ in range(self.num_workers):
            worker = Worker(
                queue=self.queue,
                results=self._action_queue,
                blocked=self._blocked,
            )
            self._worker_tasks.append(asyncio.create_task(worker.run()))
        self._collector_task = asyncio.create_task(self._collect_results())
        return self

    async def stop(self) -> None:
        await self.queue.shutdown()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        await self._action_queue.put(None)
        if self._collector_task:
            await self._collector_task
            self._collector_task = None
        self._worker_tasks.clear()
        self._exit_stack.close()

    async def _collect_results(self) -> None:
        while True:
            action = await self._action_queue.get()
            for q in list(self._listeners):
                await q.put(action)
            if action is None:
                return
            # When a workflow completes, re-queue any blocked tasks that might be unblocked
            if isinstance(action, StopAction):
                completed_id = action.task.task_id
                to_requeue: list[str] = []
                for blocked_id, blocked_task in self._blocked.items():
                    if completed_id in blocked_task.step.dependencies:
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
    def actions(self, stop_at: type[Action] | None = None) -> AsyncGenerator[AnyAction]: ...

    @overload
    def actions[T: Action](
        self,
        cls: type[T],
        stop_at: type[Action] | None = None,
    ) -> AsyncGenerator[T]: ...

    @overload
    def actions[U: Action, V: Action](
        self,
        cls: tuple[type[U], type[V]],
        stop_at: type[Action] | None = None,
    ) -> AsyncGenerator[U | V]: ...

    def actions(
        self,
        cls: Any = Action,
        stop_at: type[Action] | Callable[[Action], bool] | None = None,
    ) -> AsyncGenerator[Any]:
        """Yield every action emitted by workers. If cls is provided, it should be an Action subclass
        or a tuple of Action subclasses. If stop_at is provided, the generator will stop after yielding
        any matching action. If stop_at is a type, isinstance is used to match. If stop_at is callable,
        it should accept one Action parameter and return a bool.

        Multiple callers may use actions() generators concurrently: each receives its own independent
        stream and will receive all action events after that point.
        """
        q: asyncio.Queue[Action | None] = asyncio.Queue()
        self._listeners.append(q)

        def should_stop(action: Action) -> bool:
            if isinstance(stop_at, type):
                return isinstance(action, stop_at)
            if callable(stop_at):
                return stop_at(action)
            return False

        async def _gen() -> AsyncGenerator[Action]:
            try:
                while True:
                    item = await q.get()
                    if item is None:
                        return
                    if isinstance(item, cls):
                        yield item
                    if should_stop(item):
                        break
            finally:
                q.shutdown(immediate=True)
                self._listeners.remove(q)

        return _gen()

    async def submit(self, task: Task[PendingTaskStep]) -> asyncio.Future[Action]:
        if not self.started:
            raise ValueError("Runner not started")
        future: asyncio.Future[Action] = asyncio.get_running_loop().create_future()
        self._pending[task.task_id] = future
        await self._action_queue.put(NextAction(task=task))
        await self.queue.put(task)
        return future

    async def submit_new(
        self,
        workflow: Workflow,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        task = Task.create(workflow_name=workflow.name, message=message, context=context)
        task = task.with_step(workflow.process_initial_step(task.step))
        await self.submit(task)
        return task.task_id

    def get_future(self, task_id: str) -> asyncio.Future[Action]:
        return self._pending[task_id]

    async def run(
        self,
        workflow: Workflow,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> Action:
        if not (app_ctx := try_get_app_context()):
            app_ctx = AppContext.create(runner=self).with_workflow(workflow)
        async with self.start(app_ctx):
            task_id = await self.submit_new(workflow=workflow, message=message, context=context)
            return await self.get_future(task_id)

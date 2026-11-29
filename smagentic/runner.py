import asyncio
import logging
from collections.abc import AsyncGenerator, Callable
from contextlib import ExitStack
from typing import Any, Self, cast, overload

from pydantic import Field, PrivateAttr
from pydantic_magic import MagicModel

from smagentic.actions import Action, AnyAction, NextAction, StopAction
from smagentic.context import (
    AppContext,
    get_app_context,
    try_get_app_context,
    use_app_context,
)
from smagentic.queue import MemoryStateQueue, StateQueue
from smagentic.task import FinalizedTaskStep, PendingTaskStep, Revision, SpawnResult, Task
from smagentic.workflows import Workflow

log = logging.getLogger(__name__)


def _apply_spawn_results(task: Task[PendingTaskStep], results: dict[str, SpawnResult]) -> None:
    """Record finished children on the step that waited for them: their results, and the
    revisions they produced as imports for the node."""
    task.step.spawn_results = dict(results)
    imports = list(task.step.imports)
    for result in results.values():
        if result.produced is not None and result.produced not in imports:
            imports.append(result.produced)
    task.step.imports = imports


class TaskCancelled(Exception):
    """Recorded on the step of a task that was cancelled."""


class Worker:
    def __init__(self, runner: Runner) -> None:
        self.runner = runner

    async def run(self) -> None:
        queue = self.runner.queue
        while True:
            task = await queue.get()
            if task is None:
                break
            try:
                await self._process(task)
            except Exception:
                log.exception("Unhandled error processing task %s", task.task_id)
            finally:
                await queue.mark_done(task)

    async def _process(self, task: Task[PendingTaskStep]) -> None:
        app_ctx = get_app_context()
        runner = self.runner
        if runner._cancelled.pop(task.task_id, None) is not None:
            await runner.record(_cancelled(task))
            return

        if task.step.dependencies:
            resolved = await app_ctx.store.resolve_spawns(task.step.dependencies)
            if resolved is None:
                runner._blocked[task.task_id] = task
                # A child may have stopped while we were checking; if so (and nobody else
                # re-queued us meanwhile), go round again instead of waiting forever.
                if (
                    await app_ctx.store.resolve_spawns(task.step.dependencies) is not None
                    and runner._blocked.pop(task.task_id, None) is not None
                ):
                    await runner.queue.put(task)
                return
            _apply_spawn_results(task, resolved)

        try:
            workflow = app_ctx.workflows[task.workflow_name]
        except KeyError as exc:
            msg = f"[{task.task_id}] Unknown workflow '{task.workflow_name}'"
            log.error(msg)
            action: Action = StopAction(task=task.with_step(task.step.finalize(msg, exception=exc)))
        else:
            action = await self._step(workflow, task)
        await runner.record(action)

    async def _step(self, workflow: Workflow, task: Task[PendingTaskStep]) -> Action:
        """Process the step in a task of its own, so that `Runner.cancel` can stop it."""
        step = asyncio.create_task(workflow.process_step(task))
        self.runner._running[task.task_id] = step
        try:
            return await step
        except asyncio.CancelledError:
            current = asyncio.current_task()
            if current is not None and current.cancelling():
                raise  # The worker itself is being stopped.
            return _cancelled(task)
        finally:
            self.runner._running.pop(task.task_id, None)


def _cancelled(task: Task[PendingTaskStep]) -> StopAction:
    message = f"Cancelled in {task.step.state_name!r}"
    return StopAction(task=task.with_step(task.step.finalize(message, TaskCancelled(message))))


class Runner(MagicModel):
    num_workers: int = Field(default=1)
    queue: StateQueue = Field(default_factory=MemoryStateQueue)

    _worker_tasks: list[asyncio.Task[None]] = PrivateAttr(default_factory=list)
    _pending: dict[str, asyncio.Future[Action]] = PrivateAttr(default_factory=dict)
    _action_queue: asyncio.Queue[Action | None] = PrivateAttr(default_factory=asyncio.Queue)
    _listeners: list[asyncio.Queue[Action | None]] = PrivateAttr(default_factory=list)
    _collector_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _blocked: dict[str, Task[PendingTaskStep]] = PrivateAttr(default_factory=dict)
    _running: dict[str, asyncio.Task[Action]] = PrivateAttr(default_factory=dict)
    _cancelled: dict[str, None] = PrivateAttr(default_factory=dict)
    _exit_stack: ExitStack = PrivateAttr(default_factory=ExitStack)

    async def __aenter__(self) -> Runner:
        return self.start()  # No-op if start was already called

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    async def resume(self, task: Task[PendingTaskStep]) -> None:
        """Queue a stored pending step again (e.g. after a restart) without re-recording it."""
        await self.queue.put(task)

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
        get_app_context()  # Fail early without one
        for _ in range(self.num_workers):
            self._worker_tasks.append(asyncio.create_task(Worker(self).run()))
        self._collector_task = asyncio.create_task(self._collect_results())
        return self

    async def stop(self, *, cancel: bool = False) -> None:
        """Stop the workers. By default each finishes the step it is on; with `cancel`, steps in
        flight are abandoned (they stay queued in the store, to be re-run on restart)."""
        await self.queue.shutdown()
        if cancel:
            for worker_task in self._worker_tasks:
                worker_task.cancel()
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
                to_requeue = [
                    blocked_id
                    for blocked_id, blocked_task in self._blocked.items()
                    if completed_id in blocked_task.step.dependencies
                ]
                for blocked_id in to_requeue:
                    task = self._blocked.pop(blocked_id)
                    await self.queue.put(task)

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

    async def record(self, action: Action) -> None:
        """Record an action: the one place a task's new state is stored and announced. A task
        that stops successfully has its containers released; one that fails or is cancelled
        keeps them, to look into or to resume in, until it is released or a rerun succeeds."""
        app_ctx = get_app_context()
        if isinstance(action, StopAction):
            if action.task.step.exception is None:
                # Before recording the stop, so a finished task has no containers left.
                await self._release(app_ctx, action.task.task_id)
            elif app_ctx.nodes is not None:
                # Its sessions end (a cancelled turn may still be running); containers stay.
                await app_ctx.nodes.close_task(action.task.task_id)
        await app_ctx.store.update(action)
        if not isinstance(action, NextAction):
            # Here rather than in the collector, so a future taken after this sees the next one.
            future = self._pending.get(action.task.task_id)
            if future is not None and not future.done():
                future.set_result(action)
        await self._action_queue.put(action)
        if isinstance(action, NextAction):
            await self.queue.put(action.task)

    async def release(self, task_id: str) -> None:
        """Release a task's containers and forget them (for a task that has stopped)."""
        await self._release(get_app_context(), task_id, quietly=False)

    @staticmethod
    async def _release(app_ctx: AppContext, task_id: str, *, quietly: bool = True) -> None:
        try:
            if app_ctx.nodes is not None:
                await app_ctx.nodes.release_task(task_id)
            await app_ctx.store.delete_containers(task_id)
        except Exception:
            if not quietly:
                raise
            log.exception("[%s] Failed to release the task's containers", task_id)

    async def finish(self, task: Task[FinalizedTaskStep]) -> asyncio.Future[Action]:
        """Stop a task with a step finalized elsewhere (e.g. submitted by the user), as if a
        worker had: it is released if successful, and a parent waiting for it moves on."""
        future = self._future(task.task_id)
        await self.record(StopAction(task=task))
        return future

    async def cancel(self, task_id: str) -> asyncio.Future[Action]:
        """Stop a task that is running, queued, waiting for children or waiting for the user.
        Its step is finalized as cancelled (an error), so it keeps its containers. Raises
        ValueError if the task is unknown or has already stopped."""
        if (running := self._running.get(task_id)) is not None:
            future = self._future(task_id)
            running.cancel()
            return future
        if (blocked := self._blocked.pop(task_id, None)) is not None:
            future = self._future(task_id)
            await self.record(_cancelled(blocked))
            return future
        action = await get_app_context().store.get(task_id)
        if action is None:
            raise ValueError(f"Unknown task {task_id!r}")
        if isinstance(action, StopAction):
            raise ValueError(f"Task {task_id!r} is not running")
        future = self._future(task_id)
        if isinstance(action, NextAction):
            self._cancelled[task_id] = None  # Queued: the worker that takes it stops it.
        else:
            await self.record(_cancelled(cast(Task[PendingTaskStep], action.task)))
        return future

    def _future(self, task_id: str) -> asyncio.Future[Action]:
        future = self._pending.get(task_id)
        if future is None or future.done():
            future = asyncio.get_running_loop().create_future()
            self._pending[task_id] = future
        return future

    async def submit(self, task: Task[PendingTaskStep]) -> asyncio.Future[Action]:
        """Queue a task's pending step, recording it in the store first so that it survives a
        restart. A step its workflow says is not to be run (one waiting for the user) is only
        recorded. Returns a future for the task's next non-NextAction action."""
        if not self.started:
            raise ValueError("Runner not started")
        app_ctx = get_app_context()
        future: asyncio.Future[Action] = asyncio.get_running_loop().create_future()
        self._pending[task.task_id] = future
        self._cancelled.pop(task.task_id, None)
        workflow = app_ctx.workflows.get(task.workflow_name)
        await self.record(workflow.submitted_action(task) if workflow else NextAction(task=task))
        return future

    async def submit_new(
        self,
        workflow: Workflow,
        message: str,
        context: dict[str, Any] | None = None,
        base: Revision | None = None,
        parent_task_id: str | None = None,
    ) -> str:
        task = Task.create(
            workflow_name=workflow.name,
            message=message,
            context=context,
            base=base,
            parent_task_id=parent_task_id,
        )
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

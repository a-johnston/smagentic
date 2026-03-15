"""Runner — orchestrates task execution across the state machine."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from smagentic.actions import NextAction, PendingAction, StateResult
from smagentic.queue import StateQueue, StateTask
from smagentic.store import PendingTask, TaskStore
from smagentic.workflow import WorkflowBase

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Task result / event types
# ---------------------------------------------------------------------------

@dataclass
class TaskResult:
    task_id: str
    workflow_name: str
    final_state: str
    output: str
    context: dict[str, Any]
    steps: int
    status: Literal["success", "error", "pending_input"] = "success"
    error: str | None = None
    # Set when status == "pending_input": the question/prompt shown to the user
    pending_prompt: str | None = None
    scratch_dir: Path | None = None

    @property
    def success(self) -> bool:
        return self.status == "success"


@dataclass
class StepEvent:
    """Emitted after each state transition for observability."""
    task_id: str
    step: int
    from_state: str
    to_state: str
    message: str


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

class Worker:
    """Pulls StateTasks from a queue and executes them."""

    def __init__(
        self,
        workflows: dict[str, WorkflowBase],
        queue: StateQueue,
        results: asyncio.Queue[TaskResult],
        store: TaskStore,
        scratch_base: Path,
        events: asyncio.Queue[StepEvent] | None = None,
        # Raw workflow configs keyed by workflow name, used to populate PendingTask
        workflow_configs: dict[str, Any] | None = None,
    ) -> None:
        self._workflows = workflows
        self._queue = queue
        self._results = results
        self._store = store
        self._scratch_base = scratch_base
        self._events = events
        self._workflow_configs = workflow_configs or {}

    def _scratch_dir(self, task: StateTask) -> Path:
        return self._scratch_base / task.task_id

    async def run(self) -> None:
        """Process tasks until the queue sends a shutdown sentinel."""
        while True:
            task = await self._queue.get()
            if task is None:
                self._queue.task_done()
                break
            try:
                await self._process(task)
            except Exception:
                log.exception("Unhandled error processing task %s", task.task_id)
            finally:
                self._queue.task_done()

    async def _process(self, task: StateTask) -> None:
        from smagentic.actions import NextAction, PendingAction
        from smagentic.store import PendingTask

        workflow = self._workflows.get(task.workflow_name)
        if workflow is None:
            log.error("Unknown workflow '%s' for task %s", task.workflow_name, task.task_id)
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=task.state_name,
                output="",
                context=task.context,
                steps=task.step,
                status="error",
                error=f"Unknown workflow '{task.workflow_name}'",
                scratch_dir=self._scratch_dir(task),
            ))
            return

        scratch = self._scratch_dir(task)

        # Determine entry action: fresh task (state_name="") uses initial_action(),
        # resumed task (state_name set by resume()) starts directly.
        if task.state_name:
            # Resumed task: start at the specified state
            action: NextAction | PendingAction = NextAction(
                state=task.state_name,
                message=task.message,
                file_access=workflow.file_access_for(task.state_name),
            )
        else:
            # Fresh task: let the workflow determine the first state
            action = workflow.initial_action(task.message, task.context)

        try:
            action, task = await self._run_action_loop(task, workflow, action, scratch)
        except Exception as exc:
            log.exception("[%s] Task failed", task.task_id[:8])
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=task.state_name,
                output="",
                context=task.context,
                steps=task.step,
                status="error",
                error=str(exc),
                scratch_dir=scratch,
            ))
            return

        # action is either NextAction(state=None) [terminal] or PendingAction
        if isinstance(action, PendingAction):
            # Advance task to the user state so state_name is correct in PendingTask
            paused_state = action.state_name or task.state_name
            log.info("[%s] paused at user state '%s'", task.task_id[:8], paused_state)
            paused_task = task.next_step(paused_state, action.prompt) if action.state_name else task
            pending = PendingTask.from_task(
                task=paused_task,
                prompt=action.prompt,
                transitions=action.transitions,
                workflow_config=self._workflow_configs.get(task.workflow_name),
                previous_state_name=action.previous_state_name,
                previous_state_message=action.previous_state_message,
            )
            self._store.save(pending)
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=paused_state,
                output=action.prompt,
                context=task.context,
                steps=task.step,
                status="pending_input",
                pending_prompt=action.prompt,
                scratch_dir=scratch,
            ))
        else:
            # terminal: action.message holds the final output
            log.info("[%s] task complete (%d steps)", task.task_id[:8], task.step)
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=task.state_name,
                output=action.message,
                context=task.context,
                steps=task.step,
                status="success",
                scratch_dir=scratch,
            ))

    async def _run_action_loop(
        self,
        task: StateTask,
        workflow: WorkflowBase,
        action: NextAction | PendingAction,
        scratch: Path,
    ) -> tuple[NextAction | PendingAction, StateTask]:
        """Drive the action loop until terminal or PendingAction.

        Returns (final_action, final_task) where final_task reflects the last
        step counter and message.
        """
        from smagentic.context import TaskContext, _current

        while True:
            if isinstance(action, PendingAction):
                return action, task
            if action.state is None:
                return action, task  # terminal NextAction

            task = task.next_step(action.state, action.message, action.context_updates)
            log.info("[%s] step=%d state=%s", task.task_id[:8], task.step, task.state_name)

            ctx = TaskContext(
                task_id=task.task_id,
                scratch_dir=scratch,
                file_access=action.file_access,
            )
            token = _current.set(ctx)
            try:
                result = await workflow.execute_state(action.state, task)
            finally:
                _current.reset(token)

            if self._events is not None:
                if hasattr(result, 'payload') and "to_state" in result.payload:
                    await self._events.put(StepEvent(
                        task_id=task.task_id,
                        step=task.step,
                        from_state=result.state_name,
                        to_state=result.payload["to_state"],
                        message=result.output,
                    ))

            action = workflow.next({action.state: result})


# ---------------------------------------------------------------------------
# Runner — high-level API
# ---------------------------------------------------------------------------

@dataclass
class RunnerConfig:
    num_workers: int = 1


class Runner:
    """Manages a pool of workers and a shared task queue."""

    def __init__(
        self,
        workflows: list[WorkflowBase],
        config: RunnerConfig | None = None,
        store: TaskStore | None = None,
        scratch_base: Path | None = None,
        # Raw workflow config dicts for storing alongside pending tasks
        workflow_configs: dict[str, Any] | None = None,
    ) -> None:
        self._workflows = {w.name: w for w in workflows}
        self._config = config or RunnerConfig()
        self._store = store or TaskStore()
        self._scratch_base = scratch_base or Path(tempfile.mkdtemp(prefix="smagentic-"))
        self._workflow_configs = workflow_configs or {}
        self._queue: StateQueue = StateQueue()
        self._results: asyncio.Queue[TaskResult] = asyncio.Queue()
        self._events: asyncio.Queue[StepEvent] = asyncio.Queue()
        self._pending: dict[str, asyncio.Future[TaskResult]] = {}
        self._worker_tasks: list[asyncio.Task[None]] = []
        self._collector_task: asyncio.Task[None] | None = None
        self._started = False

    async def __aenter__(self) -> Runner:
        await self.start()
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        for _ in range(self._config.num_workers):
            worker = Worker(
                self._workflows,
                self._queue,
                self._results,
                self._store,
                self._scratch_base,
                self._events,
                self._workflow_configs,
            )
            self._worker_tasks.append(asyncio.create_task(worker.run()))
        self._collector_task = asyncio.create_task(self._collect_results())

    async def stop(self) -> None:
        for _ in self._worker_tasks:
            await self._queue.shutdown()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        if self._collector_task:
            self._collector_task.cancel()
        self._started = False

    async def _collect_results(self) -> None:
        """Route completed task results to their waiting futures."""
        while True:
            result = await self._results.get()
            future = self._pending.pop(result.task_id, None)
            if future is not None and not future.done():
                future.set_result(result)

    async def submit(
        self,
        workflow: str | WorkflowBase,
        message: str,
        context: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> asyncio.Future[TaskResult]:
        """Submit a task and return a Future that resolves to TaskResult."""
        if not self._started:
            await self.start()

        wf = workflow if isinstance(workflow, WorkflowBase) else self._workflows[workflow]
        import uuid
        resolved_task_id = task_id or str(uuid.uuid4())
        # Create scratch directory for this task
        wf.setup(resolved_task_id, self._scratch_base)
        task = StateTask.new(
            workflow_name=wf.name,
            state_name="",  # empty: worker calls initial_action()
            message=message,
            context=context,
            task_id=resolved_task_id,
        )
        future: asyncio.Future[TaskResult] = asyncio.get_event_loop().create_future()
        self._pending[task.task_id] = future
        await self._queue.put(task)
        return future

    async def resume(
        self,
        pending: PendingTask,
        message: str,
        to_state: str,
    ) -> asyncio.Future[TaskResult]:
        """Resume a task that was paused at a user state.

        `message` is the human's reply. `to_state` selects the transition.
        """
        if not self._started:
            await self.start()

        if to_state not in pending.transitions:
            raise ValueError(
                f"'{to_state}' is not a valid transition from state '{pending.state_name}'. "
                f"Valid: {pending.transitions}"
            )

        self._store.delete(pending.task_id)

        task = pending.to_state_task().next_step(state_name=to_state, message=message)
        future: asyncio.Future[TaskResult] = asyncio.get_event_loop().create_future()
        self._pending[task.task_id] = future
        await self._queue.put(task)
        return future

    async def run(
        self,
        workflow: str | WorkflowBase,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> TaskResult:
        """Submit a task and wait for its result."""
        future = await self.submit(workflow, message, context)
        return await future

    async def events(self) -> AsyncIterator[StepEvent]:
        """Async iterator over step events (for observability)."""
        while True:
            yield await self._events.get()

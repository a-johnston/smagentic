"""Runner — orchestrates task execution across the state machine."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from smagentic.agent import AgentRunner
from smagentic.queue import StateQueue, StateTask
from smagentic.store import PendingTask, TaskStore
from smagentic.workflow import Workflow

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
        workflows: dict[str, Workflow],
        queue: StateQueue,
        results: asyncio.Queue[TaskResult],
        store: TaskStore,
        events: asyncio.Queue[StepEvent] | None = None,
        # Raw workflow configs keyed by workflow name, used to populate PendingTask
        workflow_configs: dict[str, Any] | None = None,
    ) -> None:
        self._workflows = workflows
        self._queue = queue
        self._results = results
        self._store = store
        self._events = events
        self._workflow_configs = workflow_configs or {}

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
            ))
            return

        state = workflow.get_state(task.state_name)
        log.info("[%s] step=%d state=%s", task.task_id[:8], task.step, task.state_name)

        if state.terminal:
            log.info("[%s] reached terminal state '%s'", task.task_id[:8], task.state_name)
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=task.state_name,
                output=task.message,
                context=task.context,
                steps=task.step,
                status="success",
            ))
            return

        if state.user:
            log.info("[%s] reached user state '%s', saving to store", task.task_id[:8], task.state_name)
            pending = PendingTask.from_task(
                task=task,
                prompt=task.message,
                transitions=state.transitions,
                workflow_config=self._workflow_configs.get(task.workflow_name),
            )
            self._store.save(pending)
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=task.state_name,
                output=task.message,
                context=task.context,
                steps=task.step,
                status="pending_input",
                pending_prompt=task.message,
            ))
            return

        if state.agent is None:
            error = f"State '{task.state_name}' has no agent and is not terminal or user"
            log.error("[%s] %s", task.task_id[:8], error)
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=task.state_name,
                output="",
                context=task.context,
                steps=task.step,
                status="error",
                error=error,
            ))
            return

        agent_runner = AgentRunner(
            config=state.agent,
            allowed_transitions=state.transitions,
        )

        try:
            transition = await agent_runner.run(task.message)
        except Exception as exc:
            log.exception("[%s] Agent failed in state '%s'", task.task_id[:8], task.state_name)
            await self._results.put(TaskResult(
                task_id=task.task_id,
                workflow_name=task.workflow_name,
                final_state=task.state_name,
                output="",
                context=task.context,
                steps=task.step,
                status="error",
                error=str(exc),
            ))
            return

        if self._events is not None:
            await self._events.put(StepEvent(
                task_id=task.task_id,
                step=task.step,
                from_state=task.state_name,
                to_state=transition.to_state,
                message=transition.message,
            ))

        next_task = task.next_step(
            state_name=transition.to_state,
            message=transition.message,
            context_updates=transition.context_updates or {},
        )
        await self._queue.put(next_task)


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
        workflows: list[Workflow],
        config: RunnerConfig | None = None,
        store: TaskStore | None = None,
        # Raw workflow config dicts for storing alongside pending tasks
        workflow_configs: dict[str, Any] | None = None,
    ) -> None:
        self._workflows = {w.name: w for w in workflows}
        self._config = config or RunnerConfig()
        self._store = store or TaskStore()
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
        workflow: str | Workflow,
        message: str,
        context: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> asyncio.Future[TaskResult]:
        """Submit a task and return a Future that resolves to TaskResult."""
        if not self._started:
            await self.start()

        wf = workflow if isinstance(workflow, Workflow) else self._workflows[workflow]
        task = StateTask.new(
            workflow_name=wf.name,
            state_name=wf.initial_state,
            message=message,
            context=context,
            task_id=task_id,
        )
        future: asyncio.Future[TaskResult] = asyncio.get_event_loop().create_future()
        self._pending[task.task_id] = future
        await self._queue.put(task)
        return future

    async def resume(
        self,
        pending: PendingTask,
        message: str,
        to_state: str | None = None,
    ) -> asyncio.Future[TaskResult]:
        """Resume a task that was paused at a user state.

        `message` is the human's reply. `to_state` selects the transition;
        defaults to the first (and usually only) available transition.
        """
        if not self._started:
            await self.start()

        if to_state is None:
            if not pending.transitions:
                raise ValueError(f"Task '{pending.task_id}' has no transitions from user state")
            to_state = pending.transitions[0]
        elif to_state not in pending.transitions:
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
        workflow: str | Workflow,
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

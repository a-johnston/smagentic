"""Task queue — serializable units of work passed between states."""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class StateTask:
    """A single unit of work: run the agent for `state_name` with `message`."""
    task_id: str
    workflow_name: str
    state_name: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)
    # Monotonically increasing step counter for observability
    step: int = 0

    @staticmethod
    def new(
        workflow_name: str,
        state_name: str,
        message: str,
        context: dict[str, Any] | None = None,
        task_id: str | None = None,
    ) -> StateTask:
        return StateTask(
            task_id=task_id or str(uuid.uuid4()),
            workflow_name=workflow_name,
            state_name=state_name,
            message=message,
            context=context or {},
        )

    def next_step(
        self,
        state_name: str,
        message: str,
        context_updates: dict[str, Any] | None = None,
    ) -> StateTask:
        """Produce a successor StateTask after a transition."""
        new_context = dict(self.context)
        if context_updates:
            new_context.update(context_updates)
        return StateTask(
            task_id=self.task_id,
            workflow_name=self.workflow_name,
            state_name=state_name,
            message=message,
            context=new_context,
            step=self.step + 1,
        )


class StateQueue:
    """In-memory async queue of StateTasks.

    This is intentionally minimal for the MVP. In production you'd swap this
    out for a persistent backend (SQLite, Redis, etc.) without changing the
    interface.
    """

    def __init__(self) -> None:
        self._q: asyncio.Queue[StateTask | None] = asyncio.Queue()

    async def put(self, task: StateTask) -> None:
        await self._q.put(task)

    async def get(self) -> StateTask | None:
        """Return the next task, or None if the queue has been shut down."""
        return await self._q.get()

    def task_done(self) -> None:
        self._q.task_done()

    async def shutdown(self) -> None:
        """Signal workers to stop by enqueueing a sentinel."""
        await self._q.put(None)

    def qsize(self) -> int:
        return self._q.qsize()

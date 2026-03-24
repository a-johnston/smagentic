import asyncio
from abc import abstractmethod

from smagentic.magic import MagicModel
from smagentic.task import PendingTaskStep


class StateQueue(MagicModel):
    @abstractmethod
    async def put(self, task: PendingTaskStep) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get(self) -> PendingTaskStep | None:
        """Return the next task, or None if the queue has been shut down."""
        raise NotImplementedError

    @abstractmethod
    async def mark_done(self, task: PendingTaskStep) -> None:
        raise NotImplementedError

    @abstractmethod
    async def shutdown(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError


class MemoryStateQueue(StateQueue):
    """In-memory async queue of StateTasks.

    This is intentionally minimal for the MVP. In production you'd swap this
    out for a persistent backend (SQLite, Redis, etc.) without changing the
    interface.
    """

    def __init__(self) -> None:
        self._q: asyncio.Queue[PendingTaskStep | None] = asyncio.Queue()

    async def put(self, task: PendingTaskStep) -> None:
        await self._q.put(task)

    async def get(self) -> PendingTaskStep | None:
        try:
            return await self._q.get()
        except asyncio.QueueShutDown:
            return None

    async def mark_done(self, task: PendingTaskStep) -> None:
        self._q.task_done()

    async def shutdown(self) -> None:
        self._q.shutdown()

    def __len__(self) -> int:
        return self._q.qsize()

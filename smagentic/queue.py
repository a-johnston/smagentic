import asyncio
from abc import abstractmethod

from smagentic.magic import MagicModel
from smagentic.task import TaskStep


class StateQueue(MagicModel):
    @abstractmethod
    async def put(self, task: TaskStep) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get(self) -> TaskStep | None:
        """Return the next task, or None if the queue has been shut down."""
        raise NotImplementedError

    @abstractmethod
    async def mark_done(self, task: TaskStep) -> None:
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
        self._q: asyncio.Queue[TaskStep | None] = asyncio.Queue()

    async def put(self, task: TaskStep) -> None:
        await self._q.put(task)

    async def get(self) -> TaskStep | None:
        try:
            return await self._q.get()
        except asyncio.QueueShutDown:
            return None

    async def task_done(self, task: TaskStep) -> None:
        self._q.task_done()

    async def shutdown(self) -> None:
        self._q.shutdown()

    def __len__(self) -> int:
        return self._q.qsize()

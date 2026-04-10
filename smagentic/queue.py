import asyncio
from abc import abstractmethod

from smagentic.magic import MagicModel
from smagentic.task import PendingTaskStep, Task


class StateQueue(MagicModel):
    @abstractmethod
    async def put(self, task: Task[PendingTaskStep]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def get(self) -> Task[PendingTaskStep] | None:
        """Return the next task, or None if the queue has been shut down."""
        raise NotImplementedError

    @abstractmethod
    async def mark_done(self, task: Task[PendingTaskStep]) -> None:
        raise NotImplementedError

    @abstractmethod
    async def shutdown(self) -> None:
        raise NotImplementedError

    @abstractmethod
    def __len__(self) -> int:
        raise NotImplementedError


class MemoryStateQueue(StateQueue):
    """In-memory async queue of StateTasks."""

    def __init__(self) -> None:
        self._q: asyncio.Queue[Task[PendingTaskStep] | None] = asyncio.Queue()

    async def put(self, task: Task[PendingTaskStep]) -> None:
        await self._q.put(task)

    async def get(self) -> Task | None:
        try:
            return await self._q.get()
        except asyncio.QueueShutDown:
            return None

    async def mark_done(self, task: Task[PendingTaskStep]) -> None:
        self._q.task_done()

    async def shutdown(self) -> None:
        self._q.shutdown()

    def __len__(self) -> int:
        return self._q.qsize()

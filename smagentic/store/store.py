from abc import abstractmethod
from typing import Any, Self

from smagentic.actions import Action, NextAction, PendingAction, PermissionAction, StopAction
from smagentic.magic import MagicModel


def status_from_action(action: Action) -> str:
    if isinstance(action, NextAction):
        return "running"
    if isinstance(action, PendingAction):
        return "pending_input"
    if isinstance(action, PermissionAction):
        return "pending_permission"
    if isinstance(action, StopAction):
        return "error" if action.task.exception else "success"
    return "running"


class TaskStore(MagicModel, abstract=True):
    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: Any) -> None:
        pass

    @abstractmethod
    async def update(self, action: Action) -> None:
        """Save or overwrite the last known action. task_id extracted from action.task."""

    @abstractmethod
    async def get(self, task_id: str) -> Action | None:
        """Return the last known action for task_id, or None if not tracked."""

    @abstractmethod
    async def list_all(self) -> list[Action]:
        """Return the last known action for every tracked task."""

    @abstractmethod
    async def has(self, task_id: str) -> bool:
        """Return True if task_id is tracked."""


class MemoryTaskStore(TaskStore):
    def __init__(self) -> None:
        self._store: dict[str, Action] = {}

    async def update(self, action: Action) -> None:
        self._store[action.task.task_id] = action

    async def get(self, task_id: str) -> Action | None:
        return self._store.get(task_id)

    async def list_all(self) -> list[Action]:
        return list(self._store.values())

    async def has(self, task_id: str) -> bool:
        return task_id in self._store

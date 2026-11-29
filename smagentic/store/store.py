from abc import abstractmethod
from typing import Any, Self

from pydantic import BaseModel
from pydantic_magic import MagicModel

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.task import SpawnResult


def status_from_action(action: Action) -> str:
    if isinstance(action, NextAction):
        return "running"
    if isinstance(action, PendingAction):
        return "pending_input"
    if isinstance(action, StopAction):
        return "error" if action.task.step.exception else "success"
    return "running"


class ContainerRecord(BaseModel):
    """A container acquired for one (task, environment, role) key."""

    task_id: str
    environment: str
    role: str
    instance: str
    """The environment's id for the container."""
    harness: str
    workdir: str
    """The working directory inside the container, used as the ACP session's cwd."""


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

    @abstractmethod
    async def put_container(self, record: ContainerRecord) -> None:
        """Save a container record, replacing any with the same (task_id, environment, role)."""

    @abstractmethod
    async def get_container(
        self, task_id: str, environment: str, role: str
    ) -> ContainerRecord | None:
        """Return the container record for a key, or None."""

    @abstractmethod
    async def containers(self, task_id: str) -> list[ContainerRecord]:
        """Return every container record of a task."""

    @abstractmethod
    async def delete_containers(self, task_id: str) -> None:
        """Forget every container record of a task."""

    async def resolve_spawns(self, task_ids: list[str]) -> dict[str, SpawnResult] | None:
        """Check whether all spawned tasks have completed.

        Returns a dict mapping task_id → SpawnResult for every completed task,
        or None if any task is still running or unknown.
        """
        results: dict[str, SpawnResult] = {}
        for task_id in task_ids:
            action = await self.get(task_id)
            if not isinstance(action, StopAction):
                return None
            results[task_id] = SpawnResult(
                workflow_name=action.task.workflow_name,
                status=status_from_action(action),
                last_message=action.task.step.message,
                produced=action.task.latest_produced(),
            )
        return results


class MemoryTaskStore(TaskStore):
    def __init__(self) -> None:
        self._store: dict[str, Action] = {}
        self._containers: dict[tuple[str, str, str], ContainerRecord] = {}

    async def update(self, action: Action) -> None:
        self._store[action.task.task_id] = action

    async def get(self, task_id: str) -> Action | None:
        return self._store.get(task_id)

    async def list_all(self) -> list[Action]:
        return list(self._store.values())

    async def has(self, task_id: str) -> bool:
        return task_id in self._store

    async def put_container(self, record: ContainerRecord) -> None:
        self._containers[(record.task_id, record.environment, record.role)] = record

    async def get_container(
        self, task_id: str, environment: str, role: str
    ) -> ContainerRecord | None:
        return self._containers.get((task_id, environment, role))

    async def containers(self, task_id: str) -> list[ContainerRecord]:
        return [r for key, r in self._containers.items() if key[0] == task_id]

    async def delete_containers(self, task_id: str) -> None:
        for key in [key for key in self._containers if key[0] == task_id]:
            del self._containers[key]

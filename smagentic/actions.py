from collections.abc import Callable

from pydantic import Field, PrivateAttr

from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, TaskStep


class Action(MagicModel, abstract=True):
    task: TaskStep


class NextAction(Action):
    task: PendingTaskStep


class PendingAction(Action):
    task: PendingTaskStep
    prompt: str
    transitions: list[str]


class PermissionAction(Action):
    task: PendingTaskStep
    permission_id: str
    prompt: str = ""
    options: list[dict[str, str]] = Field(default_factory=list)
    _resolve: Callable[[str | None], None] | None = PrivateAttr(default=None)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, PermissionAction):
            return NotImplemented
        return self.model_dump() == other.model_dump()

    def __hash__(self) -> int:
        return id(self)

    def resolve(self, option_id: str | None = None) -> None:
        """Approve with option_id, or pass None to deny."""
        if self._resolve is None:
            raise RuntimeError("PermissionAction has no resolve handler")
        self._resolve(option_id)


class StopAction(Action):
    task: FinalizedTaskStep


AnyAction = NextAction | PendingAction | PermissionAction | StopAction

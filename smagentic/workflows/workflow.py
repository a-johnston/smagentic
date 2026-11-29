from abc import abstractmethod
from collections.abc import Collection

from pydantic_magic import NamedMagicModel

from smagentic.actions import Action, NextAction
from smagentic.task import InitialTaskStep, PendingTaskStep, Task


class Workflow(NamedMagicModel, abstract=True):
    description: str = ""

    @abstractmethod
    def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
        """Return the first pending step for the given initial step."""
        raise NotImplementedError

    def submitted_action(self, task: Task[PendingTaskStep]) -> Action:
        """The action for a pending step that was just submitted (not produced by process_step):
        NextAction to run it, or e.g. PendingAction if it waits for the user."""
        return NextAction(task=task)

    @abstractmethod
    async def process_step(self, task: Task[PendingTaskStep]) -> Action:
        """Process the given task's current step and return the resulting action."""
        raise NotImplementedError

    def apply_reply(
        self, task: Task[PendingTaskStep], transition: str | None, message: str
    ) -> Task[PendingTaskStep]:
        """The task after the user's reply to its waiting step: the step to run next. With no
        `transition`, the only one there is. Raises ValueError for a reply that doesn't fit."""
        raise ValueError(f"Workflow {self.name!r} takes no replies")

    def environment_names(self) -> list[str]:
        """The environments the workflow's steps use, the first step's first. A new task's base
        revision comes from the first of them."""
        return []

    def check_references(self, agents: Collection[str], environments: Collection[str]) -> None:
        """Raise ValueError if the workflow names an agent or environment that isn't configured,
        or uses them inconsistently. Called when a config is loaded."""

from abc import abstractmethod

from pydantic_magic import NamedMagicModel

from smagentic.actions import Action
from smagentic.task import InitialTaskStep, PendingTaskStep, Task


class Workflow(NamedMagicModel, abstract=True):
    description: str = ""

    @abstractmethod
    def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
        """Return the first pending step for the given initial step."""
        raise NotImplementedError

    @abstractmethod
    async def process_step(self, task: Task[PendingTaskStep]) -> Action:
        """Process the given task's current step and return the resulting action."""
        raise NotImplementedError

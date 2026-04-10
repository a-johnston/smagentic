from abc import abstractmethod
from pathlib import Path

from pydantic import Field

from smagentic.actions import Action
from smagentic.magic import NamedMagicModel
from smagentic.task import InitialTaskStep, PendingTaskStep, Task


class Workflow(NamedMagicModel, abstract=True):
    description: str = ""
    scratch_base: str | None = Field(default=None)

    def setup_scratch(self, task_id: str) -> Path | None:
        if self.scratch_base is None:
            return None
        scratch_dir = Path(self.scratch_base) / task_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @abstractmethod
    def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
        """Return the first pending step for the given initial step."""
        raise NotImplementedError

    @abstractmethod
    async def process_step(self, task: Task[PendingTaskStep]) -> Action:
        """Process the given task's current step and return the resulting action."""
        raise NotImplementedError

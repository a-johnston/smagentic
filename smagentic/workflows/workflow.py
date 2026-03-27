from abc import abstractmethod
from pathlib import Path
from typing import Any

from smagentic.actions import Action
from smagentic.magic import NamedMagicModel
from smagentic.task import PendingTaskStep


class Workflow(NamedMagicModel, abstract=True):
    description: str = ""

    def setup(self, task_id: str, scratch_base: Path) -> Path:
        scratch_dir = scratch_base / task_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @abstractmethod
    def get_initial_step(
        self, message: str, context: dict[str, Any] | None = None
    ) -> PendingTaskStep:
        """Return the step for the first state."""
        raise NotImplementedError

    @abstractmethod
    async def process_step(self, step: PendingTaskStep) -> Action:
        """Process the given step and return the resulting action."""
        raise NotImplementedError

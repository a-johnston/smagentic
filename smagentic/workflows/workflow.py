from abc import abstractmethod
from pathlib import Path
from typing import Any

from smagentic.actions import Action
from smagentic.magic import MagicModel
from smagentic.queue import TaskStep


class Workflow(MagicModel):
    name: str
    description: str = ""

    def setup(self, task_id: str, scratch_base: Path) -> Path:
        scratch_dir = scratch_base / task_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @abstractmethod
    def initial_task(self, message: str, context: dict[str, Any] | None = None) -> TaskStep:
        """Return the step for the first state."""
        raise NotImplementedError

    @abstractmethod
    async def process_step(self, step: TaskStep) -> Action:
        """Process the given step and return the resulting action."""
        raise NotImplementedError

"""Persistent store for tasks paused at user states, waiting for human input."""

from __future__ import annotations

import contextlib
import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from smagentic.queue import StateTask

DEFAULT_STORE_DIR = Path(
    os.environ.get("SMAGENTIC_STORE_DIR", Path.home() / ".smagentic" / "tasks")
)


@dataclass
class PendingTask:
    """A task paused at a user state, waiting for human input."""

    task_id: str
    workflow_name: str
    # The user state the task is currently sitting at
    state_name: str
    # The message the agent passed when transitioning here — shown to the user as the prompt
    prompt: str
    # Serialized StateTask fields for resumption
    task_data: dict[str, Any]
    # Valid next states the user can choose from
    transitions: list[str]
    # Raw workflow config dict (present when loaded from YAML/TOML) for reconstruction
    workflow_config: dict[str, Any] | None = None
    previous_state_name: str = ""
    previous_state_message: str = ""
    created_at: str = field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )

    @staticmethod
    def from_task(
        task: StateTask,
        prompt: str,
        transitions: list[str],
        workflow_config: dict[str, Any] | None = None,
        previous_state_name: str = "",
        previous_state_message: str = "",
    ) -> PendingTask:
        return PendingTask(
            task_id=task.task_id,
            workflow_name=task.workflow_name,
            state_name=task.state_name,
            prompt=prompt,
            task_data=asdict(task),
            transitions=transitions,
            workflow_config=workflow_config,
            previous_state_name=previous_state_name,
            previous_state_message=previous_state_message,
        )

    def to_state_task(self) -> StateTask:
        return StateTask(**self.task_data)


class TaskStore:
    """File-backed store for pending (human-input-blocked) tasks.

    Each pending task is a JSON file named <task_id>.json under the store
    directory. The store directory defaults to ~/.smagentic/tasks/ but can be
    overridden via the SMAGENTIC_STORE_DIR environment variable.
    """

    def __init__(self, directory: Path | str | None = None) -> None:
        self._dir = Path(directory) if directory else DEFAULT_STORE_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    def save(self, pending: PendingTask) -> None:
        path = self._dir / f"{pending.task_id}.json"
        path.write_text(json.dumps(asdict(pending), indent=2))

    def load(self, task_id: str) -> PendingTask:
        path = self._dir / f"{task_id}.json"
        if not path.exists():
            raise KeyError(f"No pending task '{task_id}'")
        return PendingTask(**json.loads(path.read_text()))

    def list_pending(self) -> list[PendingTask]:
        result = []
        for p in sorted(self._dir.glob("*.json"), key=lambda f: f.stat().st_mtime):
            with contextlib.suppress(Exception):
                result.append(PendingTask(**json.loads(p.read_text())))
        return result

    def delete(self, task_id: str) -> None:
        (self._dir / f"{task_id}.json").unlink(missing_ok=True)

    def exists(self, task_id: str) -> bool:
        return (self._dir / f"{task_id}.json").exists()

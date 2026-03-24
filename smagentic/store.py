import contextlib
import json
import os
from dataclasses import asdict
from pathlib import Path

from smagentic.actions import PendingAction
from smagentic.magic import MagicModel

DEFAULT_STORE_DIR = Path(
    os.environ.get("SMAGENTIC_STORE_DIR", Path.home() / ".smagentic" / "tasks")
)


class TaskStore(MagicModel):
    """File-backed store for pending tasks waiting for user input.

    Each pending task is a JSON file named <task_id>.json under the store
    directory. The store directory defaults to ~/.smagentic/tasks/ but can be
    overridden via the SMAGENTIC_STORE_DIR environment variable.
    """

    def __init__(self, directory: Path | str | None = None) -> None:
        self._dir = Path(directory) if directory else DEFAULT_STORE_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    def save(self, pending: PendingAction) -> None:
        path = self._dir / f"{pending.task.task_id}.json"
        path.write_text(json.dumps(asdict(pending), indent=2))

    def load(self, task_id: str) -> PendingAction:
        path = self._dir / f"{task_id}.json"
        if not path.exists():
            raise KeyError(f"No pending task '{task_id}'")
        return PendingAction(**json.loads(path.read_text()))

    def list_pending(self) -> list[PendingAction]:
        result = []
        for p in sorted(self._dir.glob("*.json"), key=lambda f: f.stat().st_mtime):
            with contextlib.suppress(Exception):
                result.append(PendingAction(**json.loads(p.read_text())))
        return result

    def delete(self, task_id: str) -> None:
        (self._dir / f"{task_id}.json").unlink(missing_ok=True)

    def exists(self, task_id: str) -> bool:
        return (self._dir / f"{task_id}.json").exists()

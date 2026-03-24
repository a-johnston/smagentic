from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class FileAccess(StrEnum):
    NONE = "none"
    READ = "read"
    READ_WRITE = "read_write"


@dataclass(frozen=True)
class TaskContext:
    """Execution context for one agent turn within a running task."""

    task_id: str
    scratch_dir: Path
    file_access: FileAccess

    def can_read(self) -> bool:
        return self.file_access != FileAccess.NONE

    def can_write(self) -> bool:
        return self.file_access == FileAccess.READ_WRITE


_task_context: ContextVar[TaskContext | None] = ContextVar("_smagentic_task_context", default=None)


def get_task_context() -> TaskContext:
    ctx = _task_context.get()
    if ctx is None:
        raise RuntimeError("No active smagentic task context")
    return ctx


def use_task_context(ctx: TaskContext | None) -> Token[TaskContext | None]:
    """Set the task context. Returns a token for token-based reset. Internal use only."""
    return _task_context.set(ctx)

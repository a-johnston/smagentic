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


_current: ContextVar[TaskContext | None] = ContextVar("_smagentic_task_context", default=None)


def get_task_context() -> TaskContext:
    ctx = _current.get()
    if ctx is None:
        raise RuntimeError("No active smagentic task context")
    return ctx


def get_scratch_dir() -> Path:
    return get_task_context().scratch_dir


def check_read() -> bool:
    return get_task_context().file_access != FileAccess.NONE


def check_write() -> bool:
    return get_task_context().file_access == FileAccess.READ_WRITE


def _set_context(ctx: TaskContext) -> Token:
    """Set the task context. Returns a token for token-based reset. Internal use only."""
    return _current.set(ctx)

"""Per-task execution context: scratch directory and file access permissions.

Tool implementations can call the helpers in this module to get the current
task's scratch directory and to validate access before performing file I/O.

    from smagentic.context import get_scratch_dir, check_write

    @Tool.from_function
    def write_file(path: str, content: str) -> str:
        check_write()
        full = get_scratch_dir() / path
        full.write_text(content)
        return f"wrote {path}"
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class FileAccess(StrEnum):
    """File access level granted to an agent for the task scratch directory."""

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
    """Return the context for the currently executing task.

    Raises ``RuntimeError`` if called outside of a task execution.
    """
    ctx = _current.get()
    if ctx is None:
        raise RuntimeError("No active smagentic task context")
    return ctx


def get_scratch_dir() -> Path:
    """Return the scratch directory for the currently executing task."""
    return get_task_context().scratch_dir


def check_read() -> None:
    """Raise ``PermissionError`` if the current agent has no read access."""
    ctx = get_task_context()
    if ctx.file_access == FileAccess.NONE:
        raise PermissionError(
            f"Agent in task '{ctx.task_id}' has no file access (file_access=NONE)"
        )


def check_write() -> None:
    """Raise ``PermissionError`` if the current agent does not have write access."""
    ctx = get_task_context()
    if ctx.file_access != FileAccess.READ_WRITE:
        raise PermissionError(
            f"Agent in task '{ctx.task_id}' does not have write access "
            f"(file_access={ctx.file_access.value})"
        )


def _set_context(ctx: TaskContext) -> Token:
    """Set the task context. Returns a token for token-based reset. Internal use only."""
    return _current.set(ctx)

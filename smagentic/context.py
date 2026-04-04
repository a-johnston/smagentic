from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from smagentic.workflows.workflow import Workflow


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


@dataclass
class RunnerContext:
    """Context set by the Runner for the duration of a task step's execution."""

    workflows: dict[str, Workflow] = field(default_factory=dict)


_runner_context: ContextVar[RunnerContext | None] = ContextVar(
    "_smagentic_runner_context", default=None
)


def get_runner_context() -> RunnerContext | None:
    return _runner_context.get()


def use_runner_context(ctx: RunnerContext | None) -> Token[RunnerContext | None]:
    return _runner_context.set(ctx)


def reset_runner_context(token: Token[RunnerContext | None]) -> None:
    _runner_context.reset(token)

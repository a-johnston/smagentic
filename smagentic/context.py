from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Self

if TYPE_CHECKING:
    from smagentic.permissions import PermissionPrompt
    from smagentic.runner import Runner
    from smagentic.store.store import TaskStore
    from smagentic.task import PendingTaskStep
    from smagentic.toolbox import Toolbox
    from smagentic.workflows.workflow import Workflow


class FileAccess(StrEnum):
    NONE = "none"
    READ = "read"
    READ_WRITE = "read_write"


@dataclass(frozen=True)
class TaskContext:
    """Execution context for the current task step, set by the workflow before entering the agent loop."""

    task: PendingTaskStep
    role: str


_task_context: ContextVar[TaskContext | None] = ContextVar("_smagentic_task_context", default=None)


def get_task_context() -> TaskContext:
    ctx = _task_context.get()
    if ctx is None:
        raise RuntimeError("No active smagentic task context")
    return ctx


def try_get_task_context() -> TaskContext | None:
    return _task_context.get()


def use_task_context(ctx: TaskContext | None) -> Token[TaskContext | None]:
    """Set the task context. Returns a token for token-based reset."""
    return _task_context.set(ctx)


def reset_task_context(token: Token[TaskContext | None]) -> None:
    """Reset the task context to the state captured by the token."""
    _task_context.reset(token)


@dataclass
class AppContext:
    """Application-wide context accessible via contextvar.

    Holds the shared state that components (runner, workers, states) need:
    workflows, store, and toolboxes.
    """

    store: TaskStore
    runner: Runner
    workflows: dict[str, Workflow] = field(default_factory=dict)
    toolboxes: dict[str, Toolbox] = field(default_factory=dict)
    pending_permissions: dict[str, PermissionPrompt] = field(default_factory=dict)

    def with_workflow(self, workflow: Workflow) -> Self:
        if workflow.name in self.workflows:
            raise KeyError(f"Workflow name {workflow.name} already registered")
        self.workflows[workflow.name] = workflow
        return self

    @classmethod
    def create(
        cls,
        *workflows: Workflow,
        runner: Runner | None = None,
        store: TaskStore | None = None,
    ) -> Self:
        """Helper to create an AppContext instance. By default, uses MemoryTaskStore and Runner."""
        # XXX: I don't think this should live here but it's helpful in a few places, especially test
        # code, to easily create an all in-memory context and runner.
        from smagentic.runner import Runner
        from smagentic.store import MemoryTaskStore

        return cls(
            runner=runner or Runner(),
            store=store or MemoryTaskStore(),
            workflows={wf.name: wf for wf in workflows},
        )


_app_context: AppContext | None = None


def try_get_app_context() -> AppContext | None:
    return _app_context


def require_app_context() -> AppContext:
    if _app_context:
        return _app_context
    raise RuntimeError("No active AppContext")


@contextmanager
def use_app_context(ctx: AppContext) -> Generator[AppContext]:
    if not isinstance(ctx, AppContext):
        raise ValueError(ctx)
    global _app_context
    prev = _app_context
    _app_context = ctx
    yield ctx
    _app_context = prev

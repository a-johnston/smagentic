from collections.abc import Generator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Self

from smagentic.task import Task

if TYPE_CHECKING:
    from smagentic.permissions import PermissionPrompt
    from smagentic.runner import Runner
    from smagentic.store.store import TaskStore
    from smagentic.workflows.workflow import Workflow


class FileAccess(StrEnum):
    NONE = "none"
    READ = "read"
    READ_WRITE = "read_write"


@dataclass(frozen=True)
class TaskContext:
    """Execution context for the current task step."""

    task: Task
    role: str

    def get_scratch_dir(self) -> Path:
        return get_app_context().scratch_root.expanduser() / self.task.task_id


SCRATCH_SCHEME = "scratch://"


def resolve_path(path: str) -> str:
    """Resolve a file path to an absolute filesystem path.

    - Absolute paths are returned as-is.
    - ``scratch://`` paths are resolved against the current task's scratch
      directory.  Parent (``..``) components are resolved and clamped so they
      cannot escape the scratch root.
    - Bare relative paths are rejected.
    """
    if path.startswith(SCRATCH_SCHEME):
        ctx = try_get_task_context()
        if ctx is None:
            raise ValueError(f"Cannot resolve '{path}': no active task context")
        scratch = ctx.get_scratch_dir()
        relative = path[len(SCRATCH_SCHEME) :]
        resolved = (scratch / relative).resolve()
        # Clamp: ensure the resolved path is still within the scratch dir
        scratch_resolved = scratch.resolve()
        if not resolved.is_relative_to(scratch_resolved):
            resolved = scratch_resolved
        return str(resolved)
    p = Path(path)
    if p.is_absolute():
        return path
    raise ValueError(f"Relative path '{path}' is not allowed: use an absolute path or scratch://")


def display_path(path: str, scratch_prefix: str) -> str:
    """Abbreviate an absolute path under *scratch_prefix* to ``scratch://``.

    If *path* starts with *scratch_prefix*, the prefix is replaced with
    ``scratch://``.  Otherwise *path* is returned unchanged.  This is a
    display-only transform for CLI rendering.
    """
    if scratch_prefix and path.startswith(scratch_prefix):
        suffix = path[len(scratch_prefix) :]
        return SCRATCH_SCHEME + suffix.lstrip("/")
    return path


_task_context: ContextVar[TaskContext | None] = ContextVar("_smagentic_task_context", default=None)


def get_task_context() -> TaskContext:
    ctx = _task_context.get()
    if ctx is None:
        raise RuntimeError("No active smagentic task context")
    return ctx


def try_get_task_context() -> TaskContext | None:
    return _task_context.get()


def use_task_context(ctx: TaskContext | None) -> Token[TaskContext | None]:
    return _task_context.set(ctx)


@dataclass
class AppContext:
    """Application-wide context for shared configured instances. Not context-local."""

    workflows: dict[str, Workflow]
    scratch_root: Path
    store: TaskStore
    runner: Runner
    pending_permissions: dict[str, PermissionPrompt] = field(default_factory=dict)

    async def run_workflow(
        self,
        workflow_name: str,
        message: str,
        context: dict[str, Any] | None = None,
        parent_task: Task | None | Literal[""] = "",
    ) -> str:
        """Run a workflow given by name with an initial message and context. If `parent_task` is
        provided or the argument is omitted and this method is called within a task frame, the new
        workflow run is marked as a subtask and will be required for the transition out of the
        `parent_task` to run. If `parent_task=None`, the workflow run will not be marked as a sub-
        task even if running within a task frame.

        Args:
            workflow_name: Name of the workflow to spawn.
            message: Input message to pass to the sub-workflow.
            context: Optional context dict to pass to workflow
            parent_task: Optional task to register spawned task as a subtask of
        """
        if workflow := self.workflows.get(workflow_name):
            task_id = await self.runner.submit_new(
                workflow=workflow,
                message=message,
                context=context,
            )
            if parent_task == "" and (task_context := try_get_task_context()):
                parent_task = task_context.task
            if parent_task:
                parent_task.step.spawned_task_ids.append(task_id)
            return task_id
        available = sorted(self.workflows.keys())
        raise ValueError(f"Unknown workflow '{workflow_name}', available: {available}")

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
            workflows={wf.name: wf for wf in workflows},
            runner=runner or Runner(),
            store=store or MemoryTaskStore(),
            scratch_root=Path("~/.config/smagentic/scratch"),
        )


_app_context: AppContext | None = None


def try_get_app_context() -> AppContext | None:
    return _app_context


def get_app_context() -> AppContext:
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

from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Self

from smagentic.agents import AgentSpec
from smagentic.task import Revision, Task

if TYPE_CHECKING:
    from smagentic.environments import Environment
    from smagentic.nodes import Nodes
    from smagentic.runner import Runner
    from smagentic.store import TaskStore
    from smagentic.workflows import Workflow


@dataclass
class AppContext:
    """Application-wide context for shared configured instances. Not context-local."""

    workflows: dict[str, Workflow]
    store: TaskStore
    runner: Runner
    agents: dict[str, AgentSpec] = field(default_factory=dict)
    environments: dict[str, Environment] = field(default_factory=dict)
    nodes: Nodes | None = None

    async def run_workflow(
        self,
        workflow_name: str,
        message: str,
        *,
        parent_task: Task | None,
        base: Revision | None,
        context: dict[str, Any] | None = None,
    ) -> str:
        """Submit a run of the named workflow and return its task id. With a `parent_task`, the
        new task is its child: it records the parent's id, and the parent's next step waits for it.

        Args:
            workflow_name: Name of the workflow to run.
            message: Input message for the workflow.
            parent_task: The task spawning this one, if any.
            base: The revision the new task starts from (and lands onto).
            context: Optional context for the new task.
        """
        workflow = self.workflows.get(workflow_name)
        if workflow is None:
            available = sorted(self.workflows)
            raise ValueError(f"Unknown workflow {workflow_name!r}, available: {available}")
        task_id = await self.runner.submit_new(
            workflow=workflow,
            message=message,
            context=context,
            base=base,
            parent_task_id=parent_task.task_id if parent_task else None,
        )
        if parent_task is not None:
            parent_task.step.spawned_task_ids.append(task_id)
            await self._record_spawn(parent_task)
        return task_id

    async def _record_spawn(self, parent_task: Task) -> None:
        """Store the parent's running step with its new child, so that if the step is run
        again (after a restart) it still waits for the child, rather than leaving it behind."""
        from smagentic.actions import NextAction

        stored = await self.store.get(parent_task.task_id)
        if isinstance(stored, NextAction) and stored.task.step.step_id == parent_task.step.step_id:
            await self.store.update(NextAction(task=parent_task))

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
        agents: dict[str, AgentSpec] | None = None,
        environments: dict[str, Environment] | None = None,
        nodes: Nodes | None = None,
    ) -> Self:
        """Helper to create an AppContext. By default, uses MemoryTaskStore and Runner."""
        from smagentic.runner import Runner
        from smagentic.store import MemoryTaskStore

        return cls(
            workflows={wf.name: wf for wf in workflows},
            runner=runner or Runner(),
            store=store or MemoryTaskStore(),
            agents=agents or {},
            environments=environments or {},
            nodes=nodes,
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
    try:
        yield ctx
    finally:
        _app_context = prev

from collections.abc import Callable
from typing import Any, Literal, Self, cast

from pydantic import BaseModel, Field
from pydantic_magic import MagicModel

from smagentic.util import format_exc, uuid_str


class Revision(BaseModel, frozen=True):
    """A VCS revision: a named branch and a commit in some source.

    `source` is the environment instance (container) whose branch `name` it is, or "host" for
    a branch of the host checkout. Revisions move between containers directly; only landing
    puts one on the host.
    """

    source: str
    name: str
    id: str


class SpawnResult(BaseModel):
    workflow_name: str
    status: str
    last_message: str
    produced: Revision | None = None


class TaskStep(MagicModel, abstract=True):
    state_name: str
    step_id: str = Field(default_factory=uuid_str)
    spawned_task_ids: list[str] = Field(default_factory=list)
    maybe_previous: FinalizedTaskStep | None = None
    start: Revision | None = None
    """What the node for this step starts from."""
    imports: list[Revision] = Field(default_factory=list)
    """Further revisions to import into the node, e.g. spawned children's results."""
    spawn_results: dict[str, SpawnResult] = Field(default_factory=dict)
    """The results of the children this step waited for, by task id."""

    @property
    def previous(self) -> FinalizedTaskStep:
        if not self.maybe_previous:
            raise ValueError("No previous step")
        return self.maybe_previous

    @property
    def dependencies(self) -> list[str]:
        return self.previous.spawned_task_ids


class PendingTaskStep(TaskStep):
    def finalize(
        self,
        message: str,
        exception: BaseException | None = None,
        produced: Revision | None = None,
    ) -> FinalizedTaskStep:
        dump = self.model_dump()
        dump.pop(self.get_class_discriminator())
        return FinalizedTaskStep(
            **dump,
            message=message,
            exception=format_exc(exception),
            produced=produced,
        )


class FinalizedTaskStep(TaskStep):
    message: str
    exception: str | None = Field(default=None)
    produced: Revision | None = None
    """The revision this step handed off, if any."""

    def next_step(
        self,
        state_name: str,
        *,
        start: Revision | None = None,
        imports: list[Revision] | None = None,
        spawn_results: dict[str, SpawnResult] | None = None,
    ) -> PendingTaskStep:
        return PendingTaskStep(
            state_name=state_name,
            maybe_previous=self,
            start=start or self.produced or self.start,
            imports=imports or [],
            spawn_results=spawn_results or {},
        )


class InitialTaskStep(FinalizedTaskStep):
    state_name: Literal[""] = Field(default="")  # ty: ignore[incompatible-mutable-override]


class Task[T: TaskStep](MagicModel):
    step: T
    workflow_name: str
    task_id: str = Field(default_factory=uuid_str)
    context: dict[str, Any] = Field(default_factory=dict)
    base: Revision | None = None
    """The host branch and commit the task started from, and where landing goes."""
    parent_task_id: str | None = None

    def update_context(self, **kwargs: Any) -> Self:
        self.context.update(kwargs)
        return self

    def with_step[U: TaskStep](self, next_step: U) -> Task[U]:
        return Task(
            step=next_step,
            workflow_name=self.workflow_name,
            task_id=self.task_id,
            context=self.context,
            base=self.base,
            parent_task_id=self.parent_task_id,
        )

    def map_step[U: TaskStep](self, fn: Callable[[T], U]) -> Task[U]:
        return self.with_step(fn(self.step))

    def cast[U: TaskStep](self, kind: type[U]) -> Task[U]:
        if not isinstance(self.step, kind):
            raise ValueError(f"Invalid cast {type(self.step).__name__} -> {kind.__name__}")
        return cast(Task[U], self)

    @staticmethod
    def create(
        workflow_name: str,
        message: str,
        context: dict[str, Any] | None = None,
        base: Revision | None = None,
        parent_task_id: str | None = None,
    ) -> Task[InitialTaskStep]:
        return Task(
            workflow_name=workflow_name,
            step=InitialTaskStep(message=message, start=base),
            context=context or {},
            base=base,
            parent_task_id=parent_task_id,
        )

    def latest_produced(self) -> Revision | None:
        """The most recent revision produced by any step in this task's chain."""
        step: TaskStep | None = self.step
        while step is not None:
            if isinstance(step, FinalizedTaskStep) and step.produced is not None:
                return step.produced
            step = step.maybe_previous
        return None

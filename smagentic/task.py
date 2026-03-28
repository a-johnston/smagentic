from enum import Enum
from typing import Any, Literal, Self

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.util import format_exc, uuid_str


class TaskStatus(Enum):
    SUCCESS = 1
    ERROR = 2
    PENDING_INPUT = 3


class TaskResult(MagicModel):
    task_id: str
    workflow_name: str
    final_step: FinalizedTaskStep
    status: TaskStatus


class TaskStep(MagicModel):
    workflow_name: str
    state_name: str
    task_id: str = Field(default_factory=uuid_str)
    step_id: str = Field(default_factory=uuid_str)
    step: int = 0
    maybe_previous: FinalizedTaskStep | None = None

    @property
    def previous(self) -> FinalizedTaskStep:
        if not self.maybe_previous:
            raise ValueError("No previous step")
        return self.maybe_previous

    def short_id(self) -> str:
        return self.task_id[:8] + ":" + self.step_id[:8]


class PendingTaskStep(TaskStep):
    def get_context(self) -> dict[str, Any]:
        return self.previous.context

    def finalize(
        self,
        message: str,
        exception: BaseException | None = None,
        context_updates: dict[str, Any] | None = None,
    ) -> FinalizedTaskStep:
        dump = self.model_dump()
        dump.pop(self.get_class_discriminator(), None)
        return FinalizedTaskStep(
            **dump,
            message=message,
            exception=format_exc(exception),
            context={**self.get_context(), **(context_updates or {})},
        )


class FinalizedTaskStep(TaskStep):
    message: str
    exception: str | None = Field(default=None)
    context: dict[str, Any] = Field(default_factory=dict)

    def next_task(self, next_state_name: str) -> PendingTaskStep:
        return PendingTaskStep(
            task_id=self.task_id,
            workflow_name=self.workflow_name,
            state_name=next_state_name,
            step=self.step + 1,
            maybe_previous=self,
        )

    def into_result(self) -> TaskResult:
        status = TaskStatus.ERROR if self.exception else TaskStatus.SUCCESS
        return TaskResult(
            task_id=self.task_id, workflow_name=self.workflow_name, final_step=self, status=status
        )


class InitialTaskStep(FinalizedTaskStep):
    state_name: Literal[""] = Field(default="")

    @classmethod
    def create(
        cls,
        workflow_name: str,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> Self:
        return cls(workflow_name=workflow_name, message=message, context=context or {})

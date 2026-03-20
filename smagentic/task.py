from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any
from uuid import uuid4

from smagentic.util import format_exc


class TaskStatus(Enum):
    SUCCESS = 1
    ERROR = 2
    PENDING_INPUT = 3


@dataclass
class TaskResult:
    task_id: str
    workflow_name: str
    final_step: FinalizedTaskStep
    status: TaskStatus


@dataclass(kw_only=True)
class TaskStepBase:
    workflow_name: str
    state_name: str
    task_id: str = field(default_factory=lambda: str(uuid4()))
    step_id: str = field(default_factory=lambda: str(uuid4()))
    step: int = 0
    previous: FinalizedTaskStep | None = None

    def short_id(self) -> str:
        return self.task_id[:8] + ":" + self.step_id[:8]


@dataclass(kw_only=True)
class TaskStep(TaskStepBase):
    def get_context(self) -> dict[str, Any]:
        return self.previous.context if self.previous else {}

    def finalize(
        self,
        message: str,
        exception: Exception | None = None,
        context_updates: dict[str, Any] | None = None,
    ) -> FinalizedTaskStep:
        return FinalizedTaskStep(
            **asdict(self),
            message=message,
            exception=format_exc(exception),
            context={**self.get_context(), **(context_updates or {})},
        )


@dataclass(kw_only=True)
class FinalizedTaskStep(TaskStepBase):
    message: str
    exception: str | None = field(default=None)
    context: dict[str, Any] = field(default_factory=dict)

    def next_task(self, next_state_name: str) -> TaskStep:
        return TaskStep(
            task_id=self.task_id,
            workflow_name=self.workflow_name,
            state_name=next_state_name,
            step=self.step + 1,
            previous=self,
        )

    def into_result(self) -> TaskResult:
        status = TaskStatus.ERROR if self.exception else TaskStatus.SUCCESS
        return TaskResult(
            task_id=self.task_id, workflow_name=self.workflow_name, final_step=self, status=status
        )

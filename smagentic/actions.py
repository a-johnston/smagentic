from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, TaskStatus, TaskStep


@dataclass
class SubWorkflow:
    node_id: str
    workflow: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)


class Action(MagicModel, abstract=True):
    task: TaskStep


class NextAction(Action):
    task: PendingTaskStep
    spawn: list[SubWorkflow] = Field(default_factory=list)


class PendingAction(Action):
    task: PendingTaskStep
    prompt: str
    transitions: list[str]

    def into_result(self) -> TaskResult:
        return TaskResult(
            task_id=self.task.task_id,
            workflow_name=self.task.workflow_name,
            last_action=self,
            status=TaskStatus.PENDING_INPUT,
        )


class StopAction(Action):
    task: FinalizedTaskStep

    def into_result(self) -> TaskResult:
        status = TaskStatus.ERROR if self.task.exception else TaskStatus.SUCCESS
        return TaskResult(
            task_id=self.task.task_id,
            workflow_name=self.task.workflow_name,
            last_action=self,
            status=status,
        )


class TaskResult(MagicModel):
    task_id: str
    workflow_name: str
    last_action: Action
    status: TaskStatus

from dataclasses import dataclass, field
from typing import Any

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, TaskStep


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


class StopAction(Action):
    task: FinalizedTaskStep

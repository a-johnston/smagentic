from dataclasses import dataclass, field
from typing import Any

from smagentic.task import FinalizedTaskStep, TaskStep


@dataclass
class SubWorkflow:
    node_id: str
    workflow: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class Action:
    pass


@dataclass(kw_only=True)
class NextAction(Action):
    task: TaskStep
    spawn: list[SubWorkflow] = field(default_factory=list)


@dataclass(kw_only=True)
class PendingAction(Action):
    task: TaskStep
    transitions: list[str]


@dataclass(kw_only=True)
class StopAction(Action):
    task: FinalizedTaskStep

from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, Task, TaskStep


class Action(MagicModel, abstract=True):
    task: Task[TaskStep]


class NextAction(Action):
    task: Task[PendingTaskStep]


class PendingAction(Action):
    task: Task[PendingTaskStep]
    prompt: str
    transitions: list[str]


class StopAction(Action):
    task: Task[FinalizedTaskStep]


AnyAction = NextAction | PendingAction | StopAction

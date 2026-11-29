from pydantic_magic import MagicModel

from smagentic.task import FinalizedTaskStep, PendingTaskStep, Task, TaskStep


class Action(MagicModel, abstract=True):
    task: Task[TaskStep]


class NextAction(Action):
    task: Task[PendingTaskStep]  # ty: ignore[incompatible-attribute-override]


class PendingAction(Action):
    task: Task[PendingTaskStep]  # ty: ignore[incompatible-attribute-override]
    prompt: str
    transitions: list[str]


class StopAction(Action):
    task: Task[FinalizedTaskStep]  # ty: ignore[incompatible-attribute-override]


AnyAction = NextAction | PendingAction | StopAction

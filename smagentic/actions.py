from smagentic.agents.permissions import Permission
from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, TaskStep


class Action(MagicModel, abstract=True):
    task: TaskStep


class NextAction(Action):
    task: PendingTaskStep


class PendingAction(Action):
    task: PendingTaskStep
    prompt: str
    transitions: list[str]


class PermissionAction(Action):
    task: PendingTaskStep
    permission: Permission
    tool_call_id: str
    role: str


class StopAction(Action):
    task: FinalizedTaskStep


AnyAction = NextAction | PendingAction | PermissionAction | StopAction

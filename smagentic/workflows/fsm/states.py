from collections.abc import Callable
from typing import Annotated, cast

from pydantic import PlainSerializer

from smagentic.actions import Action
from smagentic.context import FileAccess
from smagentic.magic import NamedMagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep
from smagentic.util import get_fqn, import_from_module


class State(NamedMagicModel, abstract=True):
    prompt: str = ""
    file_access: FileAccess = FileAccess.NONE

    def get_transitions(self) -> list[str]:
        return []

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        raise NotImplementedError


class TerminalState(State):
    """Reaching this state ends the current workflow. The configured prompt is used as the
    final message for optionally providing more information about this terminal state."""

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        # NB: Returning a finalized step triggers the end of the workflow
        return task.finalize(message=self.prompt)


class UserState(State):
    """Reaching this state pauses workflow execution until user input. An error is raised
    if State.execute is called on this state. Instead, the next step can be created by
    providing user inputs to apply_user_input."""

    transitions: list[str]

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        raise NotImplementedError(f"Cannot execute UserState {task.state_name}")

    def apply_user_input(
        self, task: PendingTaskStep, next_state: str, message: str
    ) -> PendingTaskStep:
        return task.finalize(message=message).next_task(next_state)


class MethodState(State):
    """State which invokes a callable and passes along its results. The configured callable
    should accept no arguments and return a string."""

    fn: Annotated[str | Callable[[], str], PlainSerializer(get_fqn)]
    to_state: str
    error_state: str = ""

    def get_transitions(self) -> list[str]:
        return [self.to_state] + ([self.error_state] if self.error_state else [])

    def get_fn(self) -> Callable[[], str]:
        # TODO: Might be better to have a stricter check via inspect to raise any typing issue
        # at config load time
        if isinstance(self.fn, str):
            return cast(Callable[[], str], import_from_module(self.fn))
        return self.fn

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        try:
            return task.finalize(self.get_fn()()).next_task(self.to_state)
        except BaseException as exc:
            finalized = task.finalize("", exception=exc)
            return finalized.next_task(self.error_state) if self.error_state else finalized

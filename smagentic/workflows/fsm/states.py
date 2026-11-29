import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, cast

from pydantic import PlainSerializer
from pydantic_magic import NamedMagicModel

from smagentic.task import PendingTaskStep, Task
from smagentic.util import get_fqn, import_from_module

if TYPE_CHECKING:
    from smagentic.context import AppContext
    from smagentic.environments import Environment


class State(NamedMagicModel, abstract=True):
    prompt: str = ""

    def get_transitions(self) -> list[str]:
        return []

    async def execute(self, task: Task[PendingTaskStep]) -> Task:
        raise NotImplementedError


class TerminalState(State):
    """Reaching this state ends the current workflow. The configured prompt is used as the
    final message for optionally providing more information about this terminal state."""

    async def execute(self, task: Task[PendingTaskStep]) -> Task:
        return task.with_step(task.step.finalize(message=self.prompt))


class UserState(State):
    """Reaching this state pauses workflow execution until user input. An error is raised
    if State.execute is called on this state. Instead, the next step can be created by
    providing user inputs to apply_user_input."""

    transitions: list[str]

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: Task[PendingTaskStep]) -> Task:
        raise NotImplementedError(f"Cannot execute UserState {task.step.state_name}")

    def apply_user_input(
        self, task: Task[PendingTaskStep], next_state: str, message: str
    ) -> Task[PendingTaskStep]:
        if next_state not in self.transitions:
            raise ValueError(
                f"Illegal transition {next_state!r} from {task.step.state_name!r};"
                f" options are {self.transitions}"
            )
        # Children's results wait at the gate for the node after it.
        step = task.step
        next_step = step.finalize(message=message).next_step(
            next_state, imports=step.imports, spawn_results=step.spawn_results
        )
        return task.with_step(next_step)


@dataclass
class MethodContext:
    """What a method state's callable gets: the task, the app, and the state's environment."""

    task: Task[PendingTaskStep]
    app: AppContext | None
    environment: Environment | None


type MethodFn = Callable[[MethodContext], str | Awaitable[str]]


class MethodState(State):
    """State which invokes a callable and passes its result along as the step's message. The
    callable receives a MethodContext and returns a string, or an awaitable of one. On an
    exception the step goes to `error_state` (with the error as its message), or the task stops
    if there is none."""

    fn: Annotated[str | MethodFn, PlainSerializer(get_fqn)]
    to_state: str
    error_state: str = ""
    environment: str | None = None
    """The name of the environment to hand to the callable."""

    def get_transitions(self) -> list[str]:
        return [self.to_state] + ([self.error_state] if self.error_state else [])

    def get_fn(self) -> MethodFn:
        if isinstance(self.fn, str):
            return cast(MethodFn, import_from_module(self.fn))
        return self.fn

    def _context(self, task: Task[PendingTaskStep]) -> MethodContext:
        from smagentic.context import try_get_app_context

        app = try_get_app_context()
        environment = None
        if self.environment is not None:
            if app is None or self.environment not in app.environments:
                raise ValueError(f"Unknown environment {self.environment!r}")
            environment = app.environments[self.environment]
        return MethodContext(task=task, app=app, environment=environment)

    async def execute(self, task: Task[PendingTaskStep]) -> Task:
        try:
            result = self.get_fn()(self._context(task))
            if inspect.isawaitable(result):
                result = await result
            return task.with_step(task.step.finalize(str(result)).next_step(self.to_state))
        except Exception as exc:
            finalized = task.step.finalize(str(exc), exception=exc)
            next_step = finalized.next_step(self.error_state) if self.error_state else finalized
            return task.with_step(next_step)

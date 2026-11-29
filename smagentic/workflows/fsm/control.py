import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from smagentic.task import Revision
from smagentic.tools import Tool

if TYPE_CHECKING:
    from smagentic.environments import Environment
    from smagentic.store import ContainerRecord


class Placed(Protocol):
    """Where an agent works: its container and the environment that manages it."""

    @property
    def environment(self) -> Environment: ...

    @property
    def record(self) -> ContainerRecord: ...


@dataclass
class TransitionCall:
    to_state: str
    message: str
    produced: Revision
    context_updates: dict[str, Any] = field(default_factory=dict)

    def __str__(self) -> str:
        return (
            f"Transitioned to {self.to_state!r} with {self.produced.name} at"
            f" {self.produced.id[:12]}. Your turn is over; stop here."
        )


def make_transition_tool(
    states: list[str],
    node: Placed,
    start: Revision | None,
    start_name: str | None,
) -> Tool:
    """The tool that ends an agent node. smagentic checks the agent's claims itself: the state
    must be one of `states`, the working tree must be clean and the branch must exist; the branch
    is then exported to the host.

    Harnesses read their tool list once per session, and a session can outlive a state (states
    sharing a role share it), so the schema and description name no states: `to_state` is
    checked here, and `current_state` tells the agent its options."""
    lock = asyncio.Lock()
    done: list[TransitionCall] = []

    async def transition(
        to_state: str,
        branch: str,
        message: str,
        context_updates: dict[str, Any] | None = None,
    ) -> TransitionCall:
        """Finish your work in the current workflow state and hand it on. Call this exactly once
        per state, after committing your work: the working tree must be clean. The states you
        can go to depend on the current state and change as the workflow moves; they are in
        your instructions, and `current_state` lists them.

        Args:
            to_state: The state to go to next: one of the current state's next states.
            branch: The branch holding your work. If you changed nothing, the branch you started from.
            message: What you did and anything the next state needs to know.
            context_updates: Optional values to store in the task's context.
        """
        async with lock:
            if done:
                raise ValueError(f"already transitioned to {done[0].to_state!r}")
            if to_state not in states:
                raise ValueError(
                    f"{to_state!r} is not a next state of the current state;"
                    f" choose one of: {', '.join(states)}"
                )
            if not await node.environment.is_clean(node.record):
                raise ValueError("working tree has uncommitted changes; commit them first")
            commit = await node.environment.resolve(node.record, branch)
            if start is not None and branch == start_name and commit == start.id:
                produced = start  # Unchanged: hand on what we were given, without an export.
            else:
                produced = await node.environment.export(node.record, branch)
            call = TransitionCall(
                to_state=to_state,
                message=message,
                produced=produced,
                context_updates=context_updates or {},
            )
            done.append(call)
            return call

    return Tool.from_function(transition, exits=True)


def make_state_tool(
    state_name: str,
    prompt: str,
    transitions: list[str],
    start_name: str | None,
    start: Revision | None,
) -> Tool:
    """A tool describing the agent's current state. Like `transition`, its schema and description
    are the same for every state; only its answer changes."""

    def current_state() -> str:
        """Describe the workflow state you are in now: its name, its instructions, the next
        states you can `transition` to and the branch you started from. The answer changes
        whenever the workflow moves on, so call this again rather than relying on an earlier
        answer."""
        lines = [f"State: {state_name}", f"Next states: {', '.join(transitions)}"]
        if start is not None:
            lines.append(f"Start from: `{start_name or start.name}` at {start.id[:12]}")
        if prompt.strip():
            lines.append(f"Instructions:\n{prompt.strip()}")
        return "\n".join(lines)

    return Tool.from_function(current_state)


type SpawnFn = Callable[[str, str, str | None], Awaitable[str]]


def make_spawn_tool(spawn: SpawnFn) -> Tool:
    async def spawn_workflow(workflow_name: str, message: str, branch: str | None = None) -> str:
        """Start a child workflow. Children run in their own containers; once you transition, the
        next state waits for all of them and gets their results and branches. Call this as many
        times as needed before transitioning.

        Args:
            workflow_name: Name of the workflow to run.
            message: The child's task.
            branch: A committed branch for the child to start from. Defaults to the branch you started from.
        """
        return await spawn(workflow_name, message, branch)

    return Tool.from_function(spawn_workflow)

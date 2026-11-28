import logging
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import Field

from smagentic.agents.agent import Agent
from smagentic.agents.session import Session
from smagentic.context import (
    FileAccess,
    TaskContext,
    get_app_context,
    try_get_app_context,
    try_get_task_context,
    use_task_context,
)
from smagentic.messages import Message, UserMessage
from smagentic.permissions import (
    LabeledPermission,
    PathRule,
    Permission,
    PermissionKind,
    PermissionKindRule,
    Permissions,
)
from smagentic.task import PendingTaskStep, Task, TaskStep
from smagentic.tool import Tool, tool
from smagentic.workflows.fsm.states import State

log = logging.getLogger(__name__)

_SESSION_CACHE: dict[str, dict[str, str]] = {}


@dataclass
class TransitionCall:
    to_state: str
    message: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)


def make_transition_tool(available_states: list[str]) -> Tool:
    # Values must be the state names: the schema advertises enum values, and agents send those.
    PossibleStates = StrEnum("PossibleStates", {state: state for state in sorted(available_states)})

    @Tool.from_function
    def transition(
        to_state: PossibleStates, message: str, context_updates: dict[str, Any] | None = None
    ) -> TransitionCall:
        """Transition from the current workflow state to the provided to_state with a message. Optionally accepts a map of
        context updates. Agents must call this when they are finished with their work.

        Args:
            to_state: Name of the state to transition to.
            message: Message to pass along to the next state.
            context_updates: Optional map of context updates.
        Returns:
            A TransitionCall instance containing the validated transition parameters.
        Raises:
            ValueError: The value of to_state is not a legal transition state.
        """
        if to_state not in available_states:
            raise ValueError(
                f"Illegal to_state={to_state!r}, options are {sorted(available_states)}"
            )
        return TransitionCall(
            to_state=str(to_state), message=message, context_updates=context_updates or {}
        )

    transition.return_to_workflow = True
    return transition


def make_spawn_tool(
    task: Task[PendingTaskStep],
) -> Tool:
    """Create a tool that spawns sub-workflow runs.

    The tool validates the workflow name, creates an initial step, and accumulates
    prepared PendingTaskStep objects for the Runner to queue later. The spawned
    task IDs are also recorded on the parent task step.
    """

    @tool
    async def spawn_workflow(
        workflow_name: str,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        """Spawn a sub-workflow run. The sub-workflow will execute in parallel and its results
        will be available to the next step in the current workflow. Call this multiple times
        to spawn multiple sub-workflows before transitioning.

        Args:
            workflow_name: Name of the workflow to spawn.
            message: Input message to pass to the sub-workflow.
            context: Optional context dict to pass to workflow
        """
        task_id = await get_app_context().run_workflow(
            workflow_name=workflow_name,
            message=message,
            context=context,
            parent_task=task,
        )
        return f"Spawned workflow '{workflow_name}' (task {task_id})"

    return spawn_workflow


def make_scratch_dir_tool(task_context: TaskContext) -> Tool:
    """Create a tool that returns the absolute scratch directory path."""
    scratch_dir = str(task_context.get_scratch_dir())

    @tool
    def get_scratch_dir() -> str:
        """Get the absolute filesystem path of this task's scratch directory.

        Use this path when calling external tools (e.g. MCP tools) that require
        absolute paths. Native smagentic tools accept ``scratch://`` paths directly.
        """
        return scratch_dir

    return get_scratch_dir


def _get_default_task_permissions(file_access: FileAccess) -> Iterable[LabeledPermission]:
    """Generate default permissions for the current task's scratch path given the agent's file access"""
    task_context = try_get_task_context()
    if not task_context:
        return
    scratch = "scratch://**"
    kinds = ([PermissionKind.Read, PermissionKind.Search] * (file_access != FileAccess.NONE)) + (
        [PermissionKind.Edit, PermissionKind.Delete, PermissionKind.Move]
        * (file_access == FileAccess.READ_WRITE)
    )
    for kind in kinds:
        permission = Permission.from_rules(PermissionKindRule(kind=kind), PathRule(path=scratch))
        yield LabeledPermission(permission=permission, allowed=True)


class AgentState(State):
    """State that runs an agent loop until the transition tool is called."""

    MAX_HINTS: ClassVar[int] = 20

    prompt: str
    agent: Agent
    transitions: list[str]
    permissions: Permissions = Field(default_factory=Permissions)
    role: str | None = None

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: Task[PendingTaskStep]) -> Task:
        transition_tool = make_transition_tool(self.transitions)
        role = self.role or self.agent.role or task.step.state_name

        task_session_cache = _SESSION_CACHE.setdefault(task.task_id, {})
        session_id = task_session_cache.get(role)
        session = Session(session_id=session_id) if session_id else self.agent.create_session()

        # Build permission stack: scratch dir defaults, then base, then accumulated
        scratch_perms = list(_get_default_task_permissions(self.file_access))
        base = self.permissions.permissions
        accumulated = task.role_permissions.get(role, Permissions()).permissions
        session.permissions = Permissions(permissions=scratch_perms + base + accumulated)

        messages: list[Message] = []
        if self.prompt:
            messages.append(UserMessage(message=self.prompt))
        messages.append(UserMessage(message=task.step.previous.message))

        task_context = TaskContext(task=task, role=role)

        extra_tools: list[Tool] = [transition_tool]
        if try_get_app_context() is not None:
            extra_tools.append(make_spawn_tool(task))
        if self.file_access != FileAccess.NONE:
            extra_tools.append(make_scratch_dir_tool(task_context))

        hints = 0

        with use_task_context(task_context):
            while True:
                response, exiting_calls = await self.agent.call(
                    messages,
                    *extra_tools,
                    session=session,
                )

                if session.session_id and role not in task_session_cache:
                    task_session_cache[role] = session.session_id

                transition_calls = [
                    call for call in exiting_calls if isinstance(call.result, TransitionCall)
                ]

                if not transition_calls:
                    hints += 1
                    msg = "No transition: please use the transition tool when you are done processing."
                    messages.append(UserMessage(message=msg))
                elif len(transition_calls) > 1:
                    hints += 1
                    msg = "Ambiguous transition: please call the transition tool at most once."
                    messages.append(UserMessage(message=msg))
                else:
                    tr = transition_calls[0].result
                    if not isinstance(tr, TransitionCall):
                        raise ValueError
                    step = task.step.finalize(message=tr.message).next_step(tr.to_state)
                    return task.with_step(step).update_context(**tr.context_updates).cast(TaskStep)

                if hints > AgentState.MAX_HINTS:
                    raise RuntimeError("AgentState did not exit correctly")

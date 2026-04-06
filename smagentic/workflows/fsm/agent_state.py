import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from pydantic import Field

from smagentic.actions import Action, PermissionAction
from smagentic.agents.agent import Agent, AgentReentry
from smagentic.agents.session import Session
from smagentic.context import FileAccess, require_app_context, try_get_app_context
from smagentic.messages import Message, PermissionPrompt, UserMessage
from smagentic.permissions import PathPermission, Permissions
from smagentic.task import FinalizedTaskStep, PendingTaskStep
from smagentic.tool import Tool, ToolKind, tool
from smagentic.workflows.fsm.states import State
from smagentic.workflows.workflow import ScratchDir

log = logging.getLogger(__name__)

_READ_KINDS = [ToolKind.Read, ToolKind.Search]
_WRITE_KINDS = [ToolKind.Read, ToolKind.Search, ToolKind.Edit, ToolKind.Delete, ToolKind.Move]
_SESSION_CACHE: dict[str, dict[str, str]] = {}


@dataclass
class TransitionCall:
    to_state: str
    message: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)


def make_transition_tool(available_states: list[str]) -> Tool:
    indexed = [(state, i) for i, state in enumerate(sorted(available_states), start=1)]
    PossibleStates = Enum("PossibleStates", indexed)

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
            to_state=to_state, message=message, context_updates=context_updates or {}
        )

    transition.return_to_workflow = True
    return transition


def make_spawn_tool(
    task: PendingTaskStep,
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
        ctx = require_app_context()
        if workflow := ctx.workflows.get(workflow_name):
            task_id = await ctx.runner.submit_new(
                workflow=workflow,
                message=message,
                context=context,
            )
            task.spawned_task_ids.append(task_id)
            return f"Spawned workflow '{workflow_name}' (task {task_id})"
        available = sorted(ctx.workflows.keys())
        raise ValueError(f"Unknown workflow '{workflow_name}', available: {available}")

    return spawn_workflow


def _scratch_permissions(task: PendingTaskStep, file_access: FileAccess) -> list[PathPermission]:
    """Build path-scoped permissions for the scratch dir based on the state's file_access level."""
    if file_access == FileAccess.NONE:
        return []
    scratch = task.context_get_instance(ScratchDir)
    if scratch is None:
        return []
    glob = scratch.path + "/**"
    kinds = _WRITE_KINDS if file_access == FileAccess.READ_WRITE else _READ_KINDS
    return [PathPermission(path=glob, kind=kind, allowed=True) for kind in kinds]


class AgentState(State):
    """State that runs an agent loop until the transition tool is called."""

    MAX_HINTS: ClassVar[int] = 20

    agent: Agent
    state_prompt: str
    transitions: list[str]
    permissions: Permissions = Field(default_factory=Permissions)
    role: str | None = None

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(
        self,
        task: PendingTaskStep,
    ) -> PendingTaskStep | FinalizedTaskStep | Action:
        transition_tool = make_transition_tool(self.transitions)
        role = self.role or self.agent.role or task.state_name

        # NB: Currently, only one instance of each type is stored by these helpers, but this uses
        # while with pop rather than if in case it's made into a stack later.
        while reentry := task.context_pop_instance(AgentReentry):
            self.agent.apply_agent_reentry(reentry)

        task_session_cache = _SESSION_CACHE.setdefault(task.task_id, {})
        session_id = task_session_cache.get(role)
        session = Session(session_id=session_id) if session_id else self.agent.create_session()

        # Build permission stack: scratch dir defaults, then base, then accumulated
        scratch_perms = _scratch_permissions(task, self.file_access)
        base = self.permissions.permissions
        accumulated = task.role_permissions.get(role, Permissions()).permissions
        session.permissions = Permissions(permissions=scratch_perms + base + accumulated)

        messages: list[Message] = [UserMessage(message=task.previous.message)]

        extra_tools: list[Tool] = [transition_tool]
        if try_get_app_context() is not None:
            extra_tools.append(make_spawn_tool(task))

        hints = 0

        while True:
            response, exiting_calls = await self.agent.call(
                messages,
                *extra_tools,
                session=session,
            )

            if session.session_id and role not in task_session_cache:
                task_session_cache[role] = session.session_id

            if prompts := response.get_content(PermissionPrompt):
                if len(prompts) > 1:
                    msg = "Expected at most one permission prompt: only processing first prompt"
                    log.warning(msg)
                return PermissionAction(
                    task=task,
                    prompt=prompts[0],
                    role=role,
                )

            transition_calls = [
                call for call in exiting_calls if isinstance(call.result, TransitionCall)
            ]

            if not transition_calls:
                hints += 1
                messages.append(
                    UserMessage(
                        message="No transition: please use the transition tool when you are done processing."
                    )
                )
            elif len(transition_calls) > 1:
                hints += 1
                messages.append(
                    UserMessage(
                        message="Ambiguous transition: please call the transition tool at most once."
                    )
                )
            else:
                transition = transition_calls[0].result
                if not isinstance(transition, TransitionCall):
                    raise ValueError
                return task.finalize(
                    message=transition.message, context_updates=transition.context_updates
                ).next_task(
                    transition.to_state,
                    spawned_task_ids=task.spawned_task_ids,
                )

            if hints > AgentState.MAX_HINTS:
                raise RuntimeError("AgentState did not exit correctly")

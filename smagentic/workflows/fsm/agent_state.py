from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from pydantic import BaseModel, Field

from smagentic.actions import Action, PermissionAction
from smagentic.agents.agent import Agent
from smagentic.agents.permissions import PathPermission, Permissions
from smagentic.agents.session import Session
from smagentic.context import FileAccess
from smagentic.messages import Message, PermissionPrompt, UserMessage
from smagentic.task import FinalizedTaskStep, PendingTaskStep
from smagentic.tool import Tool, ToolKind
from smagentic.workflows.fsm.states import State
from smagentic.workflows.workflow import ScratchDir


class SessionCache(BaseModel):
    """Maps role names to ACP session IDs for reuse across state entries."""

    sessions: dict[str, str] = Field(default_factory=dict)


class AgentReentry(BaseModel):
    """Stashed in task context for permission continuity across re-entries."""

    tool_call_id: str | None = None
    allowed: bool | None = None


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


_READ_KINDS = [ToolKind.Read, ToolKind.Search]
_WRITE_KINDS = [ToolKind.Read, ToolKind.Search, ToolKind.Edit, ToolKind.Delete, ToolKind.Move]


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

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        transition_tool = make_transition_tool(self.transitions)
        role = self.role or self.agent.role or task.state_name

        # Resolve pending permission if re-entering after a prompt
        reentry = task.context_pop_instance(AgentReentry)
        if reentry and reentry.tool_call_id is not None and reentry.allowed is not None:
            self.agent.resolve_permission(reentry.tool_call_id, reentry.allowed)

        # Restore or create session, keyed by role
        cache = task.context_get_instance(SessionCache) or SessionCache()
        session_id = cache.sessions.get(role)
        session = Session(session_id=session_id) if session_id else self.agent.create_session()

        # Build permission stack: scratch dir defaults, then base, then accumulated
        scratch_perms = _scratch_permissions(task, self.file_access)
        base = self.permissions.permissions
        accumulated = task.accumulated_permissions.get(role, Permissions()).permissions
        session.permissions = Permissions(permissions=scratch_perms + base + accumulated)

        messages: list[Message] = [UserMessage(message=task.previous.message)]

        hints = 0

        while True:
            response, exiting_calls = await self.agent.call(
                messages,
                transition_tool,
                session=session,
            )

            # Update session cache now that session_id is known
            if session.session_id and cache.sessions.get(role) != session.session_id:
                cache.sessions[role] = session.session_id
                task.context_put_instance(SessionCache, cache)

            # Check for permission prompt in response content
            prompts = response.get_content(PermissionPrompt)
            if prompts:
                prompt = prompts[0]
                finalized = task.finalize(message="")
                pending = finalized.next_task(task.state_name)
                # Carry forward accumulated permissions
                pending.accumulated_permissions = task.accumulated_permissions
                return PermissionAction(
                    task=pending,
                    permission=prompt.permission,
                    tool_call_id=prompt.tool_call_id,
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
                ).next_task(transition.to_state)

            if hints > AgentState.MAX_HINTS:
                raise RuntimeError("AgentState did not exit correctly")

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from pydantic import Field

from smagentic.actions import Action, PermissionAction
from smagentic.agents.agent import Agent
from smagentic.agents.permissions import Permissions
from smagentic.agents.session import Session
from smagentic.messages import Message, PermissionPrompt, UserMessage
from smagentic.task import FinalizedTaskStep, PendingTaskStep
from smagentic.tool import Tool
from smagentic.workflows.fsm.states import State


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

        # Restore session from context on re-entry after permission prompt
        ctx = task.get_context()
        session_id = ctx.pop("_acp_session_id", None)
        session = Session(session_id=session_id) if session_id else self.agent.create_session()

        # On re-entry after permission, resolve the pending future in the transport
        pending_tool_call_id = ctx.pop("_permission_tool_call_id", None)
        pending_allowed = ctx.pop("_permission_allowed", None)
        if pending_tool_call_id is not None and pending_allowed is not None:
            self.agent.resolve_permission(pending_tool_call_id, pending_allowed)

        # Merge base permissions with accumulated permissions for this role
        base = self.permissions.permissions
        accumulated = task.accumulated_permissions.get(role, Permissions()).permissions
        session.permissions = Permissions(permissions=base + accumulated)

        messages: list[Message] = [UserMessage(message=task.previous.message)]

        hints = 0

        while True:
            response, exiting_calls = await self.agent.call(
                messages,
                transition_tool,
                session=session,
            )

            # Check for permission prompt in response content
            prompts = response.get_content(PermissionPrompt)
            if prompts:
                prompt = prompts[0]
                # Stash session_id for re-entry
                context_updates = {"_acp_session_id": session.session_id}
                finalized = task.finalize(message="", context_updates=context_updates)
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

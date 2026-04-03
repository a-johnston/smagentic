from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from pydantic import Field

from smagentic.actions import Action, PermissionAction
from smagentic.agents.acp.acp_agent import PermissionRequestSignal
from smagentic.agents.agent import Agent
from smagentic.agents.permissions import Permissions
from smagentic.messages import Message, UserMessage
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

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        transition_tool = make_transition_tool(self.transitions)

        # TODO: Optionally fetch message history for the entire workflow run, maybe using a new "agent role"
        # attribute to distinguish from the agent itself. session.session_id is the hook point for
        # future (run_id, state_name) -> session caching.
        session = self.agent.create_session()
        session.permissions = self.permissions
        messages: list[Message] = [UserMessage(message=task.previous.message)]

        hints = 0

        while True:
            try:
                response, exiting_calls = await self.agent.call(
                    messages,
                    transition_tool,
                    session=session,
                )
                transition_calls = [
                    call for call in exiting_calls if isinstance(call.result, TransitionCall)
                ]
            except PermissionRequestSignal as sig:
                prompt = sig.prompt
                action = PermissionAction(
                    task=task,
                    permission_id=prompt.permission_id,
                    prompt=f"{prompt.title} requests permission",
                    options=[
                        {"kind": o.kind, "name": o.name, "option_id": o.option_id}
                        for o in prompt.options
                    ],
                )
                action._resolve = prompt.resolve
                return action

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

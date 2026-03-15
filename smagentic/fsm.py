"""FSM-specific state types and StateMachineWorkflow.

These types are internal to StateMachineWorkflow. The Runner never references
them directly; it uses only the shared action types from smagentic.actions.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from smagentic.actions import NextAction, PendingAction, StateResult
from smagentic.agent import Agent, _make_transition_tool, _TRANSITION_TOOL_NAME
from smagentic.context import FileAccess
from smagentic.magic import MagicModel
from smagentic.queue import StateTask
from smagentic.types import Message, Tool, ToolUseBlock
from smagentic.workflow import AgentConfig, WorkflowBase

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FSM state types
# ---------------------------------------------------------------------------

class TerminalState(MagicModel, key="terminal"):
    """Config-only node. Reaching this state ends the task successfully."""
    # No execute() — StateMachineWorkflow.next() handles terminal dispatch


class UserState(MagicModel, key="user"):
    """Config-only node. Execution pauses here until a human responds."""

    transitions: list[str]
    prompt: str = ""
    file_access: FileAccess = FileAccess.NONE
    # No execute() — StateMachineWorkflow.next() returns PendingAction before execution


class MethodState(MagicModel, key="method"):
    """FSM state that executes an arbitrary Python callable.

    fn() takes no arguments; it accesses task context via module-level helpers
    (get_task_context(), get_scratch_dir()). The Worker sets the ContextVar
    before calling execute(), so fn() can safely call those helpers.
    """

    model_config = {"arbitrary_types_allowed": True}

    fn: Callable[[], str]
    to_state: str
    error_state: str | None = None
    file_access: FileAccess = FileAccess.NONE

    async def execute(self, state_name: str, task: StateTask) -> StateResult:
        """Execute fn(). On error with error_state set, return StateResult(error=exc).
        On error with no error_state, re-raise.

        The Worker sets the ContextVar before calling this method;
        fn() can safely call get_task_context() / get_scratch_dir().
        """
        try:
            output = self.fn()
            return StateResult(state_name=state_name, output=output, payload={})
        except Exception as exc:
            if self.error_state is not None:
                return StateResult(state_name=state_name, output="", payload={}, error=exc)
            raise


class AgentState(MagicModel, key="agent"):
    """FSM state that runs an agent loop until the transition tool is called."""

    model_config = {"arbitrary_types_allowed": True}

    agent_config: AgentConfig
    transitions: list[str]
    turn_limit: int = 20
    file_access: FileAccess = FileAccess.NONE

    async def execute(self, state_name: str, task: StateTask) -> StateResult:
        """Run the agent loop until transition fires or turn_limit is reached."""
        transition_tool = _make_transition_tool(self.transitions)
        all_tools = list(self.agent_config.tools) + [transition_tool]
        agent = Agent(config=self.agent_config, tools=all_tools)

        messages: list[Any] = [Message(role="user", content=task.message)]

        for turn in range(self.turn_limit):
            log.debug("[%s] turn %d/%d in state '%s'", task.task_id[:8], turn + 1, self.turn_limit, state_name)
            response, messages = await agent.run_with_history(messages)

            # Check for transition call
            transition = self._extract_transition(response.message)
            if transition is not None:
                return StateResult(
                    state_name=state_name,
                    output=transition["message"],
                    payload={
                        "to_state": transition["to_state"],
                        "transition_message": transition["message"],
                        "context_updates": transition.get("context_updates", {}),
                    },
                )

            # No tool calls and no transition — nudge the agent
            tool_calls = self._extract_tool_uses(response.message)
            if not tool_calls and turn < self.turn_limit - 1:
                messages.append(Message(
                    role="user",
                    content=(
                        "You must call the `transition` tool to complete your work. "
                        "Please do so now."
                    ),
                ))

        raise RuntimeError(
            f"Agent in state '{state_name}' exceeded turn_limit ({self.turn_limit})"
        )

    def _extract_transition(self, message: Any) -> dict[str, Any] | None:
        if not isinstance(message.content, list):
            return None
        for block in message.content:
            if isinstance(block, ToolUseBlock) and block.name == _TRANSITION_TOOL_NAME:
                return block.input
        return None

    def _extract_tool_uses(self, message: Any) -> list[Any]:
        if not isinstance(message.content, list):
            return []
        return [b for b in message.content if isinstance(b, ToolUseBlock)]


# ---------------------------------------------------------------------------
# StateMachineWorkflow
# ---------------------------------------------------------------------------

FSMState = AgentState | MethodState | UserState | TerminalState


class StateMachineWorkflow(WorkflowBase, key="state_machine"):
    """Concrete workflow implementation using a finite state machine."""

    model_config = {"arbitrary_types_allowed": True}

    initial_state: str
    states: dict[str, FSMState]

    def model_post_init(self, __context: Any) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.initial_state not in self.states:
            raise ValueError(
                f"initial_state '{self.initial_state}' not found in states: {list(self.states)}"
            )
        for state_name, state in self.states.items():
            if state_name == "__root__":
                raise ValueError("State name '__root__' is reserved")
            transitions = []
            if isinstance(state, AgentState):
                transitions = state.transitions
            elif isinstance(state, MethodState):
                transitions = [state.to_state]
                if state.error_state:
                    transitions.append(state.error_state)
            elif isinstance(state, UserState):
                transitions = state.transitions
            # TerminalState has no transitions
            for target in transitions:
                if target not in self.states:
                    raise ValueError(
                        f"State '{state_name}' has transition to unknown state '{target}'"
                    )

    def initial_action(self, message: str, context: dict[str, Any]) -> NextAction:
        return NextAction(
            state=self.initial_state,
            message=message,
            file_access=self.file_access_for(self.initial_state),
        )

    def file_access_for(self, state_name: str) -> FileAccess:
        state = self.states.get(state_name)
        if state is None or isinstance(state, TerminalState):
            return FileAccess.NONE
        return state.file_access  # AgentState, MethodState, UserState all have file_access

    async def execute_state(self, state_name: str, task: StateTask) -> StateResult:
        state = self.states[state_name]
        if isinstance(state, (UserState, TerminalState)):
            raise ValueError(
                f"execute_state() called for config-only state '{state_name}' "
                f"({type(state).__name__}). This is a bug — next() should have "
                f"returned PendingAction or NextAction(state=None) before execution."
            )
        return await state.execute(state_name, task)

    def next(self, results: dict[str, StateResult]) -> NextAction | PendingAction:
        assert len(results) == 1, "Sequential execution expects exactly one result"
        state_name, result = next(iter(results.items()))
        state = self.states[state_name]

        if isinstance(state, AgentState):
            to_state_name = result.payload["to_state"]
            transition_message = result.payload.get("transition_message", result.output)
            context_updates = result.payload.get("context_updates", {})
            return self._dispatch_target(
                to_state_name, transition_message, context_updates,
                previous_state_name=state_name,
                previous_state_message=result.output,
            )

        if isinstance(state, MethodState):
            if result.error is not None:
                # error_state is guaranteed set when execute() returns StateResult with error
                error_state = state.error_state
                assert error_state is not None
                return self._dispatch_target(
                    error_state, repr(result.error), {},
                    previous_state_name=state_name,
                    previous_state_message=result.output,
                )
            return self._dispatch_target(
                state.to_state, result.output, {},
                previous_state_name=state_name,
                previous_state_message=result.output,
            )

        raise ValueError(f"next() called with result for unhandled state type: {type(state)}")

    def _dispatch_target(
        self,
        to_state_name: str,
        message: str,
        context_updates: dict[str, Any],
        previous_state_name: str,
        previous_state_message: str,
    ) -> NextAction | PendingAction:
        if to_state_name not in self.states:
            raise ValueError(
                f"Transition to unknown state '{to_state_name}' at runtime"
            )
        target = self.states[to_state_name]

        if isinstance(target, TerminalState):
            return NextAction(state=None, message=message, context_updates=context_updates)

        if isinstance(target, UserState):
            return PendingAction(
                transitions=target.transitions,
                prompt=target.prompt,
                state_name=to_state_name,
                previous_state_name=previous_state_name,
                previous_state_message=previous_state_message,
            )

        return NextAction(
            state=to_state_name,
            message=message,
            file_access=target.file_access,
            context_updates=context_updates,
        )

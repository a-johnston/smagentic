"""FSM-specific state types and StateMachineWorkflow.

These types are internal to StateMachineWorkflow. The Runner never references
them directly; it uses only the shared action types from smagentic.actions.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationInfo, field_validator

from smagentic.actions import StateResult
from smagentic.agent import Agent, _make_transition_tool
from smagentic.context import FileAccess
from smagentic.magic import MagicModel
from smagentic.providers.base import Provider
from smagentic.queue import StateTask
from smagentic.types import Message, Tool

log = logging.getLogger(__name__)

_TRANSITION_TOOL_NAME = "transition"


# ---------------------------------------------------------------------------
# AgentConfig (moved from workflow.py, fields updated)
# ---------------------------------------------------------------------------

class AgentConfig(BaseModel):
    """Provider + prompt + tools for a single agent execution."""

    provider: Provider
    system_prompt: str
    tools: list[Tool] = []

    @field_validator("provider", mode="before")
    @classmethod
    def _resolve_provider(cls, v: Any, info: ValidationInfo) -> Any:
        if isinstance(v, str):
            providers: dict[str, Provider] = (info.context or {}).get("providers", {})
            if v not in providers:
                raise ValueError(f"Unknown provider '{v}'. Available: {list(providers)}")
            return providers[v]
        return v

    @field_validator("tools", mode="before")
    @classmethod
    def _resolve_tools(cls, v: Any, info: ValidationInfo) -> Any:
        if not isinstance(v, list):
            return v
        ctx_tools: dict[str, Tool] = (info.context or {}).get("tools", {})
        resolved = []
        for item in v:
            if isinstance(item, str):
                if item not in ctx_tools:
                    raise ValueError(f"Unknown tool '{item}'. Available: {list(ctx_tools)}")
                resolved.append(ctx_tools[item])
            else:
                resolved.append(item)
        return resolved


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
        from smagentic.types import ToolUseBlock
        if not isinstance(message.content, list):
            return None
        for block in message.content:
            if isinstance(block, ToolUseBlock) and block.name == _TRANSITION_TOOL_NAME:
                return block.input
        return None

    def _extract_tool_uses(self, message: Any) -> list[Any]:
        from smagentic.types import ToolUseBlock
        if not isinstance(message.content, list):
            return []
        return [b for b in message.content if isinstance(b, ToolUseBlock)]

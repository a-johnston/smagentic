"""FSM-specific state types and StateMachineWorkflow.

These types are internal to StateMachineWorkflow. The Runner never references
them directly; it uses only the shared action types from smagentic.actions.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationInfo, field_validator

from smagentic.actions import StateResult
from smagentic.context import FileAccess
from smagentic.magic import MagicModel
from smagentic.providers.base import Provider
from smagentic.queue import StateTask
from smagentic.types import Tool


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

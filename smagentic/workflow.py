"""Abstract Workflow base and AgentConfig."""

from __future__ import annotations

from abc import abstractmethod
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationInfo, field_validator

from smagentic.actions import NextAction, PendingAction, StateResult
from smagentic.context import FileAccess
from smagentic.magic import MagicModel
from smagentic.providers.base import Provider
from smagentic.queue import StateTask
from smagentic.types import Tool


class AgentConfig(BaseModel):
    """Everything needed to run an agent in a state.

    When loaded from config, `provider` and `tools` can be name strings that
    resolve against the workflow's provider/tool registry via Pydantic context:

        AgentConfig(provider="implementer", tools=["write_file"], system_prompt="...")
    """

    provider: Provider
    system_prompt: str
    tools: list[Tool] = []
    max_turns: int = 20

    @field_validator("provider", mode="before")
    @classmethod
    def _resolve_provider(cls, v: Any, info: ValidationInfo) -> Any:
        if isinstance(v, str):
            providers: dict[str, Any] = (info.context or {}).get("providers", {})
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


class Workflow(MagicModel, abstract=True):
    """Abstract base for all workflow implementations.

    The runner interacts with workflows only through these methods and the
    shared types (NextAction, PendingAction, StateResult). Concrete workflow
    implementations must not expose internal state types to the runner.
    """

    name: str
    description: str = ""

    def setup(self, task_id: str, scratch_base: Path) -> Path:
        """Create scratch directory. Called by Runner.submit()."""
        scratch_dir = scratch_base / task_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @abstractmethod
    def initial_action(self, message: str, context: dict[str, Any]) -> NextAction:
        """Return the action for the first state."""
        ...

    @abstractmethod
    def next(self, results: dict[str, StateResult]) -> NextAction | PendingAction:
        """Route to the next state given completed results."""
        ...

    @abstractmethod
    async def execute_state(self, state_name: str, task: StateTask) -> StateResult:
        """Execute the named state and return its result."""
        ...

    def file_access_for(self, state_name: str) -> FileAccess:
        """Return the FileAccess level for the named state. Default: NONE."""
        return FileAccess.NONE

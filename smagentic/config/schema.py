"""Pydantic models for workflow config files (YAML / TOML)."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field

from smagentic.providers.base import Provider
from smagentic.types import Tool
from smagentic.workflow import AgentConfig


class StateConfig(BaseModel):
    transitions: list[str] = Field(default_factory=list)
    # AgentConfig already handles provider/tool name resolution via instance validators
    agent: AgentConfig | None = None
    terminal: bool = False
    user: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    def to_state_kwargs(self) -> dict[str, Any]:
        return {
            "transitions": self.transitions,
            "agent": self.agent,
            "terminal": self.terminal,
            "user": self.user,
            "metadata": self.metadata,
        }


class WorkflowConfig(BaseModel):
    name: str
    initial_state: str
    description: str = ""
    # providers and tools are validated first (field order matters in Pydantic v2)
    # so that state configs can reference them by name string.
    providers: Annotated[
        dict[str, Provider],
        Provider.mapping_keys_validator(separator=":"),
    ] = Field(default_factory=dict)
    tools: Annotated[
        dict[str, Tool],
        BeforeValidator(Tool.dict_key_to_id_validator),
    ] = Field(default_factory=dict)
    states: dict[str, StateConfig]

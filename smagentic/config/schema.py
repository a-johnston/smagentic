"""Pydantic models for workflow config files (YAML / TOML)."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import BaseModel, BeforeValidator, Field

from smagentic.providers.base import Provider
from smagentic.types import Tool
from smagentic.workflow import AgentConfig


def preprocess_providers(raw: dict[str, Any]) -> dict[str, Any]:
    """Normalize provider dict: "type:name" keys inject "type" into the value and use "name" as key.

    Example: {"anthropic:fast": {"model": "..."}} → {"fast": {"type": "anthropic", "model": "..."}}
    """
    result = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            value = dict(value)
            if ":" in key:
                type_key, name = key.split(":", 1)
                value.setdefault("type", type_key)
            else:
                name = key
            result[name] = value
        else:
            result[key] = value
    return result


def preprocess_tools(raw: dict[str, Any]) -> dict[str, Any]:
    """Inject 'name' field into each tool spec from its dict key if not already present."""
    result = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            value = dict(value)
            value.setdefault("name", key)
        result[key] = value
    return result


class StateConfig(BaseModel):
    transitions: list[str] = Field(default_factory=list)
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
    providers: Annotated[dict[str, Provider], BeforeValidator(preprocess_providers)] = Field(
        default_factory=dict
    )
    tools: Annotated[dict[str, Tool], BeforeValidator(preprocess_tools)] = Field(
        default_factory=dict
    )
    states: dict[str, StateConfig]

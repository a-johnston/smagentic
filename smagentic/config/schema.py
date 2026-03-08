"""Pydantic models for workflow config files (YAML / TOML)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class ToolConfig(BaseModel):
    name: str
    description: str
    parameters: dict[str, Any]
    # Dotted import path to a Python callable, e.g. "mypackage.tools.write_file"
    handler: str


class AgentConfig(BaseModel):
    provider: Literal["anthropic", "ollama"] = "anthropic"
    model: str
    system_prompt: str
    tools: list[ToolConfig] = Field(default_factory=list)
    max_turns: int = 20
    # Provider-specific options
    provider_options: dict[str, Any] = Field(default_factory=dict)


class StateConfig(BaseModel):
    transitions: list[str] = Field(default_factory=list)
    agent: AgentConfig | None = None
    terminal: bool = False
    user: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_terminal(self) -> StateConfig:
        if not self.transitions and not self.terminal and not self.user:
            self.terminal = True
        return self


class WorkflowConfig(BaseModel):
    name: str
    initial_state: str
    description: str = ""
    states: dict[str, StateConfig]

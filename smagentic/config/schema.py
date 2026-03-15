"""Pydantic models for workflow config files (YAML / TOML)."""

from __future__ import annotations

from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, BeforeValidator, Field

from smagentic.context import FileAccess
from smagentic.fsm import AgentState, StateMachineWorkflow, TerminalState, UserState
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


class AgentStateConfig(BaseModel):
    """Config schema for an AgentState."""
    type: Literal["agent"] = "agent"
    transitions: list[str]
    agent_config: AgentConfig
    turn_limit: int = 20
    file_access: FileAccess = FileAccess.NONE

    def to_fsm_state(self) -> AgentState:
        return AgentState(
            agent_config=self.agent_config,
            transitions=self.transitions,
            turn_limit=self.turn_limit,
            file_access=self.file_access,
        )


class TerminalStateConfig(BaseModel):
    type: Literal["terminal"] = "terminal"

    def to_fsm_state(self) -> TerminalState:
        return TerminalState()


class UserStateConfig(BaseModel):
    type: Literal["user"] = "user"
    transitions: list[str]
    prompt: str = ""
    file_access: FileAccess = FileAccess.NONE

    def to_fsm_state(self) -> UserState:
        return UserState(transitions=self.transitions, prompt=self.prompt, file_access=self.file_access)


AnyStateConfig = Annotated[
    Union[AgentStateConfig, TerminalStateConfig, UserStateConfig],
    Field(discriminator="type")
]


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
    states: dict[str, AnyStateConfig]

    def to_workflow(self) -> StateMachineWorkflow:
        return StateMachineWorkflow(
            name=self.name,
            description=self.description,
            initial_state=self.initial_state,
            states={name: cfg.to_fsm_state() for name, cfg in self.states.items()},
        )

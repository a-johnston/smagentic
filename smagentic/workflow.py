"""Workflow and State definitions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from smagentic.providers.base import Provider
from smagentic.types import Tool


@dataclass
class AgentConfig:
    """Everything needed to run an agent in a state."""
    provider: Provider
    model: str
    system_prompt: str
    tools: list[Tool] = field(default_factory=list)
    # Maximum LLM turns within a single state invocation before we error
    max_turns: int = 20


@dataclass
class State:
    """A node in the workflow graph."""
    # Names of states this state can transition to. Empty means terminal.
    transitions: list[str] = field(default_factory=list)
    agent: AgentConfig | None = None
    # If True, reaching this state ends the task successfully.
    terminal: bool = False
    # If True, execution pauses here and waits for a human to provide input.
    # The message passed by the previous agent is shown to the user as a prompt.
    # user states must have at least one transition and no agent.
    user: bool = False
    # Optional metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.transitions and not self.terminal and not self.user:
            # A state with no transitions and not marked terminal is implicitly terminal
            self.terminal = True


@dataclass
class Workflow:
    """A named collection of states forming a directed graph."""
    name: str
    states: dict[str, State]
    initial_state: str
    # Optional description shown in CLI / logs
    description: str = ""

    def __post_init__(self) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.initial_state not in self.states:
            raise ValueError(
                f"initial_state '{self.initial_state}' not found in states: {list(self.states)}"
            )
        for state_name, state in self.states.items():
            for target in state.transitions:
                if target not in self.states:
                    raise ValueError(
                        f"State '{state_name}' has transition to unknown state '{target}'"
                    )
            # Note: agent=None with transitions is only caught at runtime (worker),
            # not at definition time, to allow partial workflow construction in tests.

    def get_state(self, name: str) -> State:
        try:
            return self.states[name]
        except KeyError as exc:
            raise ValueError(f"Unknown state '{name}' in workflow '{self.name}'") from exc

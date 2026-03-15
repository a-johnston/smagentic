"""Shared action and result types passed between Runner and Workflow implementations."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from smagentic.context import FileAccess

if TYPE_CHECKING:
    from smagentic.workflow import Workflow


@dataclass
class StateResult:
    """Per-state completion record produced after executing one state."""

    state_name: str
    output: str
    payload: dict[str, Any] = field(default_factory=dict)
    error: Exception | None = None


@dataclass
class SubWorkflow:
    """A sub-workflow to spawn as part of a fan-out step (future parallelism)."""

    node_id: str
    workflow: Workflow
    message: str
    context: dict[str, Any] = field(default_factory=dict)


@dataclass
class NextAction:
    """Describes an immediately runnable next step."""

    state: str | None  # None = terminal
    message: str = ""
    file_access: FileAccess = FileAccess.NONE
    context_updates: dict[str, Any] = field(default_factory=dict)
    spawn: list[SubWorkflow] = field(default_factory=list)


@dataclass
class PendingAction:
    """Describes a pause point requiring human input."""

    transitions: list[str]
    prompt: str
    state_name: str = ""  # The user state name where execution paused
    previous_state_name: str = ""
    previous_state_message: str = ""

"""Core types for smagentic message passing and tool calling."""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import BeforeValidator, ConfigDict

from smagentic.magic import RegisteredMagicModel

# ---------------------------------------------------------------------------
# Content blocks — canonical internal representation
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    text: str
    type: Literal["text"] = field(default="text", init=False)


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: Literal["tool_use"] = field(default="tool_use", init=False)


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = field(default="tool_result", init=False)


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]

    def text(self) -> str:
        """Extract plain text from this message."""
        if isinstance(self.content, str):
            return self.content
        parts = [b.text for b in self.content if isinstance(b, TextBlock)]
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def _resolve_handler(v: Any) -> Any:
    """Accept a dotted import path string or a plain callable."""
    if isinstance(v, str):
        module_path, _, attr = v.rpartition(".")
        if not module_path:
            raise ValueError(f"Cannot import '{v}': must be a dotted path like 'pkg.mod.fn'")
        mod = importlib.import_module(module_path)
        return getattr(mod, attr)
    return v


class Tool(RegisteredMagicModel):
    """A tool available to an agent.

    Can be defined once and referenced by name in agent configs:

        Tool(name="write_file", description="...", parameters={...}, handler=my_fn)
        # later:
        AgentConfig(tools=["write_file"], ...)
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object
    handler: Annotated[Any, BeforeValidator(_resolve_handler)]


# ---------------------------------------------------------------------------
# Provider response
# ---------------------------------------------------------------------------

@dataclass
class CompletionResponse:
    message: Message
    stop_reason: str  # "end_turn", "tool_use", "max_tokens", etc.
    usage: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# State transition (result of an agent calling the transition tool)
# ---------------------------------------------------------------------------

@dataclass
class TransitionCall:
    to_state: str
    message: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)

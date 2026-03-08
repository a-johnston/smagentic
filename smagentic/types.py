"""Core types for smagentic message passing and tool calling."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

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

@dataclass
class Tool:
    """A tool available to an agent."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object
    handler: Any  # Callable[[dict[str, Any]], str] — sync or async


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

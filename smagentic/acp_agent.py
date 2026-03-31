import json
from collections.abc import Sequence
from typing import Any

from pydantic import Field, PrivateAttr, field_validator

from smagentic.agent import Agent
from smagentic.messages import (
    AssistantMessage,
    Message,
    TextContent,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.tool import Tool

log = __import__("logging").getLogger(__name__)


def _format_messages(messages: Sequence[Message], prefix: str = "") -> str:
    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    for msg in messages:
        if isinstance(msg, UserMessage):
            parts.append(f"User: {msg.message}")
        elif isinstance(msg, AssistantMessage):
            texts = [c.text for c in msg.get_content(TextContent)]
            if texts:
                parts.append(f"Assistant: {' '.join(texts)}")
        elif isinstance(msg, ToolMessage):
            for r in msg.tool_results:
                parts.append(f"Tool result ({r.tool_call.name}): {r.get_str_result()}")
    return "\n\n".join(p for p in parts if p)


def _build_tool_preamble(tools: Sequence[Tool]) -> str:
    if not tools:
        return ""
    lines = [
        "You have the following tools available. To invoke a tool, respond with exactly one line:",
        'TOOL_CALL: tool_name({"param": "value"})',
        "",
        "Tools:",
    ]
    for t in tools:
        params = ", ".join(
            f"{pname}: {prop.get('type', 'any')}"
            for pname, prop in t.parameters.get("properties", {}).items()
        )
        lines.append(f"- {t.name}({params}) — {t.description}")
    return "\n".join(lines)


def _parse_tool_call_line(text: str) -> tuple[str, dict[str, Any]] | None:
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("TOOL_CALL:"):
            continue
        rest = line[len("TOOL_CALL:") :].strip()
        paren_pos = rest.find("(")
        if paren_pos == -1:
            continue
        name = rest[:paren_pos].strip()
        args_str = rest[paren_pos + 1 :]
        if args_str.endswith(")"):
            args_str = args_str[:-1]
        try:
            kwargs = json.loads(args_str)
            if isinstance(kwargs, dict):
                return name, kwargs
        except json.JSONDecodeError, ValueError:
            pass
    return None


class AcpAgent(Agent):
    url: str = Field(default="http://localhost:8000")
    agent_name: str
    command: list[str] | None = Field(default=None)
    session_metadata: dict[str, Any] = Field(default_factory=dict)

    _client: Any | None = PrivateAttr(default=None)
    _session_client: Any | None = PrivateAttr(default=None)
    _process: Any | None = PrivateAttr(default=None)
    _messages_sent_count: int = PrivateAttr(default=0)

    @field_validator("agent_name")
    @classmethod
    def _agent_name_not_empty(cls, v: str) -> str:
        if not v:
            raise ValueError("agent_name must not be empty")
        return v

    async def call(
        self, messages: list[Message], *extra_tools: Tool
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        raise NotImplementedError

from typing import Any

from pydantic import Field, PrivateAttr, field_validator

from smagentic.agent import Agent
from smagentic.messages import AssistantMessage, Message, ToolResult
from smagentic.tool import Tool

log = __import__("logging").getLogger(__name__)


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

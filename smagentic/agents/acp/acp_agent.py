# smagentic/agents/acp.py
import logging
from collections.abc import Sequence
from typing import Self

from pydantic import model_validator

from smagentic.agents.acp.transport import AcpTransport
from smagentic.agents.agent import Agent
from smagentic.agents.session import Session
from smagentic.messages import (
    AssistantMessage,
    Message,
    TextContent,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.tool import Tool
from smagentic.toolboxes import get_toolbox_tools

log = logging.getLogger(__name__)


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


class AcpAgent(Agent):
    transport: AcpTransport

    @model_validator(mode="after")
    def _require_name(self) -> Self:
        if not self.name:
            raise ValueError("AcpAgent requires a non-empty 'name'")
        return self

    async def close(self) -> None:
        # TODO: This is not used. Find a place or rm it
        await self.transport.close()

    async def call(
        self,
        messages: list[Message],
        *extra_tools: Tool,
        session: Session | None = None,
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        session = session or Session()

        tool_server = await self.transport.get_tool_server(session)

        open_set: set[str] = {tb.name for tb in self.toolboxes if tb.default_open}

        async def update_tools():
            toolbox_tools = await get_toolbox_tools(self.toolboxes, open_set, update_tools)
            await tool_server.set_tools([*self.tools, *extra_tools, *toolbox_tools])

        await update_tools()
        new_messages = messages[session.messages_sent_count :]
        run_input = _format_messages(new_messages, prefix=self.system_prompt)

        run_result = await self.transport.run(run_input, session)
        response = AssistantMessage(content=[TextContent(text=run_result)])
        messages.append(response)
        session.messages_sent_count = len(messages)

        return response, tool_server.get_exiting_tool_calls()

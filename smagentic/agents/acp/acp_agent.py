# smagentic/agents/acp.py
import logging
from collections.abc import Sequence
from typing import Self

from pydantic import model_validator

from smagentic.agents.acp.tool_server import ToolServer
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
from smagentic.toolbox import Toolbox, get_toolbox_tools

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


_MANAGEMENT_TOOL_NAMES = {"open_toolboxes", "close_toolboxes"}


def _wrap_management_tools(
    all_tools: list[Tool],
    base_tools: list[Tool],
    toolboxes: list[Toolbox],
    open_set: set[str],
    tool_server: ToolServer,
) -> list[Tool]:
    """Wrap open/close toolbox handlers so they refresh the ToolServer after mutation.

    When the ACP process calls open_toolboxes or close_toolboxes via MCP call_tool,
    the wrapper: (1) runs the original handler (mutates open_set), (2) recomputes the
    full tool list, (3) calls tool_server.update_tools which sends a list_changed
    notification through the MCP request context.
    """
    result: list[Tool] = []
    for t in all_tools:
        if t.name in _MANAGEMENT_TOOL_NAMES:
            original_handler = t.get_callable()

            async def _wrapped(_handler=original_handler, **kwargs) -> str:
                output = await _handler(**kwargs)
                toolbox_tools = await get_toolbox_tools(toolboxes, open_set)
                new_tools = [*base_tools, *toolbox_tools]
                new_tools = _wrap_management_tools(
                    new_tools, base_tools, toolboxes, open_set, tool_server
                )
                await tool_server.update_tools(new_tools)
                return output

            result.append(t.model_copy(update={"handler": _wrapped}))
        else:
            result.append(t)
    return result


class AcpAgent(Agent):
    transport: AcpTransport

    @model_validator(mode="after")
    def _require_name(self) -> Self:
        if not self.name:
            raise ValueError("AcpAgent requires a non-empty 'name'")
        return self

    async def close(self) -> None:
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
        base_tools = [*self.tools, *extra_tools]
        toolbox_tools = await get_toolbox_tools(self.toolboxes, open_set)
        all_tools = [*base_tools, *toolbox_tools]

        if self.toolboxes:
            all_tools = _wrap_management_tools(
                all_tools, base_tools, self.toolboxes, open_set, tool_server
            )

        await tool_server.set_tools(all_tools)

        new_messages = messages[session.messages_sent_count :]
        run_input = _format_messages(new_messages, prefix=self.system_prompt)

        try:
            run_result = await self.transport.run(run_input, session)
        except Exception as exc:
            log.exception("ACP transport run failed")
            return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

        response = AssistantMessage(content=[TextContent(text=run_result)])
        messages.append(response)
        session.messages_sent_count = len(messages)

        return response, tool_server.get_exiting_tool_calls()

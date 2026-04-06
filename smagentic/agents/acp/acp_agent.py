# smagentic/agents/acp.py
import logging
from collections.abc import Sequence
from typing import Self

from pydantic import model_validator

from smagentic.agents.acp.tool_server import ToolCallCapture
from smagentic.agents.acp.transport import AcpTransport
from smagentic.agents.agent import Agent, AgentReentry, PermissionAgentReentry
from smagentic.agents.session import Session
from smagentic.messages import (
    AssistantMessage,
    Message,
    PermissionPrompt,
    TextContent,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.tool import Tool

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


def _capture_to_result(capture: ToolCallCapture, call_id: str) -> ToolResult:
    """Convert a ToolCallCapture from the ToolServer into a smagentic ToolResult."""
    tool_call = ToolCall(id=call_id, name=capture.tool.name, kwargs=capture.arguments)
    if capture.error is not None:
        return ToolResult(
            tool_call=tool_call,
            result=f"Error: {capture.error}",
            is_error=True,
            return_to_workflow=capture.tool.return_to_workflow,
        )
    return ToolResult(
        tool_call=tool_call,
        result=capture.result,
        return_to_workflow=capture.tool.return_to_workflow,
    )


class AcpAgent(Agent):
    transport: AcpTransport

    @model_validator(mode="after")
    def _require_name(self) -> Self:
        if not self.name:
            raise ValueError("AcpAgent requires a non-empty 'name'")
        return self

    def apply_agent_reentry(self, agent_reentry: AgentReentry) -> None:
        if isinstance(agent_reentry, PermissionAgentReentry):
            self.transport.resolve_permission(agent_reentry.tool_call_id, agent_reentry.allowed)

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
        tool_server.set_tools(list(extra_tools))

        new_messages = messages[session.messages_sent_count :]
        run_input = _format_messages(new_messages, prefix=self.system_prompt)

        try:
            run_result = await self.transport.run(run_input, session)
        except Exception as exc:
            log.exception("ACP transport run failed")
            return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

        if isinstance(run_result, PermissionPrompt):
            return AssistantMessage(content=[run_result]), []
        if not isinstance(run_result, str):
            raise RuntimeError(f"Unexpected transport result type: {type(run_result)}")

        response = AssistantMessage(content=[TextContent(text=run_result)])
        messages.append(response)
        session.messages_sent_count = len(messages)

        # Check for workflow-exiting tool calls that were captured by the ToolServer
        exiting_results = tool_server.get_exiting_tool_calls()
        if exiting_results:
            results = [
                _capture_to_result(cap, f"acp-mcp-{i}") for i, cap in enumerate(exiting_results)
            ]
            return response, results

        return response, []

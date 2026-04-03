# smagentic/agents/acp.py
import asyncio
import inspect
import json
from collections.abc import Sequence
from typing import Any, Self

from pydantic import model_validator

from smagentic.agents.acp.transport import AcpTransport
from smagentic.agents.agent import Agent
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

log = __import__("logging").getLogger(__name__)


class PermissionRequestSignal(Exception):
    def __init__(self, prompt: PermissionPrompt) -> None:
        self.prompt = prompt
        super().__init__(f"Permission requested: {prompt.tool_call_id}")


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
    transport: AcpTransport

    @model_validator(mode="after")
    def _require_name(self) -> Self:
        if not self.name:
            raise ValueError("AcpAgent requires a non-empty 'name'")
        return self

    def create_session(self) -> Session:
        resume = getattr(self.transport, "_resume_session", None)
        if resume is not None:
            self.transport._resume_session = None  # type: ignore[union-attr]
            return resume
        return Session()

    async def close(self) -> None:
        await self.transport.close()

    async def call(
        self,
        messages: list[Message],
        *extra_tools: Tool,
        session: Session | None = None,
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        session = session or Session()
        all_tools = list(extra_tools)
        tool_map = {t.name: t for t in all_tools}

        while True:
            prefix_parts = [p for p in [self.system_prompt, _build_tool_preamble(all_tools)] if p]
            prefix = "\n\n".join(prefix_parts)
            new_messages = messages[session.messages_sent_count :]
            run_input = _format_messages(new_messages, prefix=prefix)

            try:
                run_result = await self.transport.run(run_input, session)
            except Exception as exc:
                log.exception("ACP transport run failed")
                return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

            if isinstance(run_result, PermissionPrompt):
                raise PermissionRequestSignal(run_result)
            if not isinstance(run_result, str):
                raise RuntimeError(f"Unexpected transport result type: {type(run_result)}")
            response_text = run_result
            response = AssistantMessage(content=[TextContent(text=response_text)])
            messages.append(response)
            session.messages_sent_count = len(messages)

            parsed = _parse_tool_call_line(response_text)
            if parsed is None:
                return response, []

            name, kwargs = parsed
            tool = tool_map.get(name)
            call_id = f"acp-{session.messages_sent_count}"

            if tool is None:
                error_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=f"Error: unknown tool '{name}'",
                    is_error=True,
                )
                return response, [error_result]

            try:
                if inspect.iscoroutinefunction(tool.handler):
                    output = await tool.handler(**kwargs)
                else:
                    output = await asyncio.to_thread(tool.get_callable(), **kwargs)
                tool_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=output,
                    return_to_workflow=tool.return_to_workflow,
                )
            except Exception as exc:
                log.exception("Tool '%s' raised", name)
                tool_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=f"Error: {exc}",
                    is_error=True,
                    return_to_workflow=tool.return_to_workflow,
                )

            if tool_result.return_to_workflow:
                return response, [tool_result]

            messages.append(ToolMessage(tool_results=[tool_result]))
            # _session.messages_sent_count not updated here — ToolMessage is sent on next iteration

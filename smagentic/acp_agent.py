import asyncio
import inspect
import json
from collections.abc import Sequence
from typing import Any

from acp_sdk.client import Client
from pydantic import Field, PrivateAttr, field_validator

from smagentic.agent import Agent
from smagentic.messages import (
    AssistantMessage,
    Message,
    TextContent,
    ToolCall,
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
    # TODO: acp-sdk Session does not currently accept metadata; this field is reserved
    # for future use when the protocol adds metadata support.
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

    async def _ensure_connected(self) -> None:
        if self._session_client is not None:
            return

        if self.command:
            self._process = await asyncio.create_subprocess_exec(
                *self.command,
                stdout=asyncio.subprocess.DEVNULL,
                stderr=asyncio.subprocess.DEVNULL,
            )
            await asyncio.sleep(1.0)

        client = Client(base_url=self.url)
        await client.__aenter__()
        self._client = client
        self._session_client = client.session()

    async def close(self) -> None:
        if self._client is not None:
            await self._client.__aexit__(None, None, None)
            self._client = None
        self._session_client = None
        if self._process is not None:
            self._process.terminate()
            try:
                await asyncio.wait_for(self._process.wait(), timeout=5.0)
            except TimeoutError:
                self._process.kill()
            self._process = None
        self._messages_sent_count = 0

    async def call(
        self, messages: list[Message], *extra_tools: Tool
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        try:
            await self._ensure_connected()
        except Exception as exc:
            log.exception("Failed to connect to ACP agent")
            return AssistantMessage(content=[TextContent(text=f"Error connecting: {exc}")]), []

        all_tools = list(extra_tools)
        tool_map = {t.name: t for t in all_tools}

        while True:
            prefix_parts = [p for p in [self.system_prompt, _build_tool_preamble(all_tools)] if p]
            prefix = "\n\n".join(prefix_parts)
            new_messages = messages[self._messages_sent_count :]
            run_input = _format_messages(new_messages, prefix=prefix)

            try:
                assert self._session_client is not None
                run = await self._session_client.run_sync(run_input, agent=self.agent_name)
                run.raise_for_status()
            except Exception as exc:
                log.exception("ACP run failed; resetting session")
                self._session_client = None
                self._client = None
                self._messages_sent_count = 0
                return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

            response_text = str(run.output[0]) if run.output else ""
            response = AssistantMessage(content=[TextContent(text=response_text)])
            messages.append(response)
            self._messages_sent_count = len(messages)

            parsed = _parse_tool_call_line(response_text)
            if parsed is None:
                return response, []

            name, kwargs = parsed
            tool = tool_map.get(name)
            call_id = f"acp-{self._messages_sent_count}"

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
                )

            if tool_result.return_to_workflow:
                return response, [tool_result]

            messages.append(ToolMessage(tool_results=[tool_result]))
            # _messages_sent_count not updated here — ToolMessage is sent on next iteration

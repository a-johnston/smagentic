"""Ollama provider using the official ollama-python package."""

from __future__ import annotations

import uuid
from typing import Any

import ollama

from smagentic.types import (
    CompletionResponse,
    ContentBlock,
    Message,
    TextBlock,
    Tool,
    ToolResultBlock,
    ToolUseBlock,
)


class OllamaProvider:
    """Wraps the ollama-python async client."""

    def __init__(self, host: str = "http://localhost:11434") -> None:
        self._client = ollama.AsyncClient(host=host)

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
        model: str,
    ) -> CompletionResponse:
        ollama_messages = [{"role": "system", "content": system}]
        for msg in messages:
            ollama_messages.extend(_to_ollama_messages(msg))

        ollama_tools = [_to_ollama_tool(t) for t in tools] if tools else None

        kwargs: dict[str, Any] = {"model": model, "messages": ollama_messages}
        if ollama_tools:
            kwargs["tools"] = ollama_tools

        response = await self._client.chat(**kwargs)
        msg = response.message

        content: list[ContentBlock] = []
        stop_reason = "end_turn"

        if msg.tool_calls:
            stop_reason = "tool_use"
            for tc in msg.tool_calls:
                fn = tc.function
                args = dict(fn.arguments) if fn.arguments else {}
                content.append(ToolUseBlock(id=str(uuid.uuid4()), name=fn.name, input=args))

        if msg.content:
            content.append(TextBlock(text=msg.content))

        return CompletionResponse(
            message=Message(role="assistant", content=content),
            stop_reason=stop_reason,
        )


def _to_ollama_messages(msg: Message) -> list[dict[str, Any]]:
    """Convert one internal Message to one or more ollama message dicts.

    Tool results need to become separate "tool" role messages in the
    OpenAI-style format that ollama uses.
    """
    if isinstance(msg.content, str):
        return [{"role": msg.role, "content": msg.content}]

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []

    for block in msg.content:
        if isinstance(block, TextBlock):
            text_parts.append(block.text)
        elif isinstance(block, ToolUseBlock):
            tool_calls.append({
                "id": block.id,
                "type": "function",
                "function": {"name": block.name, "arguments": block.input},
            })
        elif isinstance(block, ToolResultBlock):
            tool_results.append({
                "role": "tool",
                "content": block.content,
            })

    if tool_results:
        return tool_results

    result: dict[str, Any] = {"role": msg.role, "content": "\n".join(text_parts)}
    if tool_calls:
        result["tool_calls"] = tool_calls
    return [result]


def _to_ollama_tool(tool: Tool) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }

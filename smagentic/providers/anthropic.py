"""Anthropic provider (Claude models)."""

from __future__ import annotations

import os
from typing import Any

import anthropic
from pydantic import PrivateAttr

from smagentic.providers.base import Provider
from smagentic.types import (
    CompletionResponse,
    ContentBlock,
    Message,
    TextBlock,
    Tool,
    ToolResultBlock,
    ToolUseBlock,
)


class AnthropicProvider(Provider, key="anthropic"):
    api_key: str | None = None

    _client: anthropic.AsyncAnthropic = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._client = anthropic.AsyncAnthropic(
            api_key=self.api_key or os.environ.get("ANTHROPIC_API_KEY")
        )

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
    ) -> CompletionResponse:
        sdk_messages = [_to_sdk_message(m) for m in messages]
        sdk_tools = [_to_sdk_tool(t) for t in tools]

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 8192,
            "system": system,
            "messages": sdk_messages,
        }
        if sdk_tools:
            kwargs["tools"] = sdk_tools

        response = await self._client.messages.create(**kwargs)  # type: ignore[arg-type]

        content: list[ContentBlock] = []
        for block in response.content:
            if block.type == "text":
                content.append(TextBlock(text=block.text))
            elif block.type == "tool_use":
                content.append(ToolUseBlock(id=block.id, name=block.name, input=dict(block.input)))  # type: ignore[arg-type]

        return CompletionResponse(
            message=Message(role="assistant", content=content),
            stop_reason=response.stop_reason or "end_turn",
            usage={"input": response.usage.input_tokens, "output": response.usage.output_tokens},
        )


def _to_sdk_message(msg: Message) -> dict[str, Any]:
    if isinstance(msg.content, str):
        return {"role": msg.role, "content": msg.content}

    sdk_content: list[dict[str, Any]] = []
    for block in msg.content:
        if isinstance(block, TextBlock):
            sdk_content.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolUseBlock):
            sdk_content.append({
                "type": "tool_use",
                "id": block.id,
                "name": block.name,
                "input": block.input,
            })
        elif isinstance(block, ToolResultBlock):
            sdk_content.append({
                "type": "tool_result",
                "tool_use_id": block.tool_use_id,
                "content": block.content,
                "is_error": block.is_error,
            })
    return {"role": msg.role, "content": sdk_content}


def _to_sdk_tool(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    }

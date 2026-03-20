"""Anthropic provider (Claude models)."""

from __future__ import annotations

import os
from typing import Any

import anthropic
from pydantic import PrivateAttr

from smagentic.messages import (
    Message,
    ModelResponse,
    TextBlock,
    ToolBlock,
    ToolCall,
    ToolResult,
)
from smagentic.providers.provider import Provider
from smagentic.tool import Tool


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
    ) -> ModelResponse:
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

        response = await self._client.messages.create(**kwargs)

        content: list[ToolBlock] = []
        for block in response.content:
            if block.type == "text":
                content.append(TextBlock(text=block.text))
            elif block.type == "tool_use":
                content.append(ToolCall(id=block.id, name=block.name, input=dict(block.input)))

        return ModelResponse(
            message=Message(role="assistant", content=content),
            meta={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "stop_reason": response.stop_reason,
            },
        )


def _to_sdk_message(msg: Message) -> dict[str, Any]:
    if isinstance(msg.tool_blocks, str):
        return {"role": msg.role, "content": msg.tool_blocks}

    sdk_content: list[dict[str, Any]] = []
    for block in msg.tool_blocks:
        if isinstance(block, TextBlock):
            sdk_content.append({"type": "text", "text": block.text})
        elif isinstance(block, ToolCall):
            sdk_content.append(
                {
                    "type": "tool_use",
                    "id": block.id,
                    "name": block.name,
                    "input": block.kwargs,
                }
            )
        elif isinstance(block, ToolResult):
            sdk_content.append(
                {
                    "type": "tool_result",
                    "tool_use_id": block.tool_use_id,
                    "content": block.result,
                    "is_error": block.is_error,
                }
            )
    return {"role": msg.role, "content": sdk_content}


def _to_sdk_tool(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    }

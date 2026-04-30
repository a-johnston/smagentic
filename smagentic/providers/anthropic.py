import os
from typing import TYPE_CHECKING, Any

from anthropic import types
from pydantic import PrivateAttr

from smagentic.messages import (
    AssistantMessage,
    Content,
    Message,
    TextContent,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.providers.provider import Provider
from smagentic.tool import Tool

if TYPE_CHECKING:
    import anthropic


class AnthropicProvider(Provider):
    _client: Any = PrivateAttr(default=None)

    def _get_client(self) -> anthropic.AsyncAnthropic:
        import anthropic

        if not self._client:
            self._client = anthropic.AsyncAnthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        return self._client

    async def get_message(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
    ) -> AssistantMessage:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 8192,
            "system": system,
            "messages": [_to_anthropic_message(m) for m in messages],
        }
        if tools:
            kwargs["tools"] = [_to_anthropic_tool(t) for t in tools]

        response: anthropic.types.Message = await self._get_client().messages.create(**kwargs)

        content: list[Content] = []
        for block in response.content:
            if isinstance(block, types.TextBlock):
                content.append(TextContent(text=block.text))
            elif isinstance(block, types.ToolUseBlock):
                content.append(ToolCall(id=block.id, name=block.name, kwargs=dict(block.input)))

        return AssistantMessage(
            content=content,
            meta={
                "input_tokens": response.usage.input_tokens,
                "output_tokens": response.usage.output_tokens,
                "stop_reason": response.stop_reason,
            },
        )


def _to_anthropic_message(msg: Message) -> dict[str, Any]:
    role = msg.get_type_key()
    if isinstance(msg, ToolMessage):
        role = "user"
        content = list(map(_to_anthropic_tool_result, msg.tool_results))
    elif isinstance(msg, AssistantMessage):
        content = list(map(_to_anthropic_content, msg.content))
    elif isinstance(msg, UserMessage):
        content = [_to_anthropic_content(TextContent(text=msg.message))]
    return {"role": role, "content": content}


def _to_anthropic_tool_result(result: ToolResult) -> dict[str, Any]:
    return {
        "type": "tool_result",
        "tool_use_id": result.tool_call.id,
        "content": result.get_str_result(),
        "is_error": result.is_error,
    }


def _to_anthropic_content(content: Content) -> dict[str, Any]:
    if isinstance(content, TextContent):
        return {"type": "text", "text": content.text}
    if isinstance(content, ToolCall):
        return {
            "type": "tool_use",
            "id": content.id,
            "name": content.name,
            "input": content.kwargs,
        }
    if isinstance(content, ToolCall):
        return {
            "type": "tool_use",
            "id": content.id,
            "name": content.name,
            "input": content.kwargs,
        }
    raise ValueError(f"Unhandled content type {type(content)}")


def _to_anthropic_tool(tool: Tool) -> dict[str, Any]:
    return {
        "name": tool.name,
        "description": tool.description,
        "input_schema": tool.parameters,
    }

import uuid
from typing import Any

import ollama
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


class OllamaProvider(Provider, key="ollama"):
    host: str = "http://localhost:11434"

    _client: ollama.AsyncClient = PrivateAttr()

    def model_post_init(self, __context: Any) -> None:
        self._client = ollama.AsyncClient(host=self.host)

    async def complete(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
    ) -> ModelResponse:
        ollama_messages = [{"role": "system", "content": system}]
        for msg in messages:
            ollama_messages.extend(_to_ollama_messages(msg))

        response = await self._client.chat(
            model=self.model,
            messages=ollama_messages,
            tools=[_to_ollama_tool(t) for t in tools] if tools else None,
        )
        msg = response.message

        content: list[ToolBlock] = []

        if msg.tool_calls:
            for tc in msg.tool_calls:
                fn = tc.function
                args = dict(fn.arguments) if fn.arguments else {}
                content.append(ToolCall(id=str(uuid.uuid4()), name=fn.name, input=args))

        if msg.content:
            content.append(TextBlock(text=msg.content))

        return ModelResponse(
            message=Message(role="assistant", content=content),
        )


def _to_ollama_messages(msg: Message) -> list[dict[str, Any]]:
    if isinstance(msg.tool_blocks, str):
        return [{"role": msg.role, "content": msg.tool_blocks}]

    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    tool_results: list[dict[str, Any]] = []

    for block in msg.tool_blocks:
        if isinstance(block, TextBlock):
            text_parts.append(block.text)
        elif isinstance(block, ToolCall):
            tool_calls.append(
                {
                    "id": block.id,
                    "type": "function",
                    "function": {"name": block.name, "arguments": block.kwargs},
                }
            )
        elif isinstance(block, ToolResult):
            tool_results.append(
                {
                    "role": "tool",
                    "content": block.result,
                }
            )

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

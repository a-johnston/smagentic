from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from pydantic import PrivateAttr

from smagentic.messages import (
    AssistantMessage,
    Content,
    Message,
    TextContent,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from smagentic.optional import require
from smagentic.providers.provider import Provider
from smagentic.tool import Tool
from smagentic.util import uuid_str

if TYPE_CHECKING:
    import ollama


class OllamaProvider(Provider, key="ollama"):
    host: str = "http://localhost:11434"

    _client: Any = PrivateAttr(default=None)

    def _get_client(self) -> ollama.AsyncClient:
        import ollama

        require("ollama", "ollama")
        if not self._client:
            self._client = ollama.AsyncClient(host=self.host)
        return self._client

    async def get_message(
        self,
        *,
        system: str,
        messages: list[Message],
        tools: list[Tool],
    ) -> AssistantMessage:
        import ollama

        ollama_messages: list[ollama.Message] = []
        if system:
            ollama_messages.append(ollama.Message(role="system", content=system))
        for message in messages:
            ollama_messages.extend(_to_ollama_message(message))

        response = await self._get_client().chat(
            model=self.model,
            messages=ollama_messages,
            tools=[_to_ollama_tool(t) for t in tools] if tools else None,
        )
        message = response.message
        content: list[Content] = []
        if response.message.content:
            content.append(TextContent(text=response.message.content))
        content.extend(map(_from_ollama_tool_call, response.message.tool_calls or []))
        return AssistantMessage(content=content)


def _to_ollama_message(msg: Message) -> Iterator[ollama.Message]:
    import ollama

    if isinstance(msg, ToolMessage):
        for result in msg.tool_results:
            yield ollama.Message(
                role="tool",
                tool_name=result.tool_call.name,
                content=result.get_str_result(),
            )
    elif isinstance(msg, AssistantMessage):
        yield ollama.Message(
            role="assistant",
            content="\n".join(c.text for c in msg.get_content(TextContent)),
            tool_calls=list(map(_to_ollama_tool_call, msg.get_content(ToolCall))),
        )
    elif isinstance(msg, UserMessage):
        yield ollama.Message(
            role="user",
            content=msg.message,
        )
    else:
        raise ValueError(f"Unkown message type {type(msg)}")


def _to_ollama_tool(tool: Tool) -> dict[str, Any]:
    # TODO: Construct this with ollama types instead
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters,
        },
    }


def _to_ollama_tool_call(call: ToolCall) -> ollama.Message.ToolCall:
    import ollama

    function = ollama.Message.ToolCall.Function(
        name=call.name,
        arguments=call.kwargs,
    )
    return ollama.Message.ToolCall(function=function)


def _from_ollama_tool_call(call: ollama.Message.ToolCall) -> ToolCall:
    return ToolCall(
        id=uuid_str(),
        name=call.function.name,
        kwargs=dict(call.function.arguments),
    )

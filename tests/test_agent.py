import pytest

from smagentic.agent import CommonAgent
from smagentic.messages import (
    AssistantMessage,
    Message,
    TextContent,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from smagentic.tool import Tool

from .helpers import MockProvider


@pytest.mark.asyncio
async def test_agent_single_call_no_tools():
    response = AssistantMessage(content=[TextContent(text="Hello")])
    provider = MockProvider(responses=[response])
    agent = CommonAgent(name="agent", provider=provider)
    result, _ = await agent.call([UserMessage(message="Hi")])
    assert response == result


@pytest.mark.asyncio
async def test_agent_executes_tool_calls():
    calls_made = []

    @Tool.from_function
    def echo(text: str) -> str:
        calls_made.append(text)
        return f"echo:{text}"

    responses = [
        AssistantMessage(content=[ToolCall(id="t1", name="echo", kwargs={"text": "hello"})]),
        AssistantMessage(content=[TextContent(text="I sure called that tool")]),
    ]
    provider = MockProvider(responses=responses)
    agent = CommonAgent(name="agent", provider=provider, tools=[echo])
    messages: list[Message] = [UserMessage(message="do the thing")]

    result, _ = await agent.call(messages)

    assert calls_made == ["hello"]
    assert result.content == [TextContent(text="I sure called that tool")]
    # The updated messages include assistant turn + tool result
    assert any(isinstance(m, ToolMessage) for m in messages)

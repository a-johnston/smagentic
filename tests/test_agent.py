"""Tests for the single-pass Agent class."""
from __future__ import annotations

import pytest
from pydantic import PrivateAttr

from smagentic.agent import Agent
from smagentic.providers.base import Provider
from smagentic.types import (
    CompletionResponse,
    Message,
    TextBlock,
    ToolResultBlock,
    ToolUseBlock,
)
from smagentic.workflow import AgentConfig


class MockProvider(Provider, key="mock_agent"):
    model: str = "mock"
    _responses: list[CompletionResponse] = PrivateAttr(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def complete(self, *, system, messages, tools) -> CompletionResponse:
        r = self._responses[self._index]
        self._index += 1
        return r


def make_provider(responses):
    p = MockProvider()
    p._responses = responses
    return p


@pytest.mark.asyncio
async def test_agent_single_pass_returns_completion():
    """Agent.run() sends one request and returns the CompletionResponse."""
    response = CompletionResponse(
        message=Message(role="assistant", content="Hello"),
        stop_reason="end_turn",
    )
    provider = make_provider([response])
    config = AgentConfig(provider=provider, system_prompt="You are helpful")
    agent = Agent(config=config, tools=[])
    result = await agent.run([Message(role="user", content="Hi")])
    assert result.stop_reason == "end_turn"


@pytest.mark.asyncio
async def test_agent_executes_tool_calls():
    """Agent executes tool calls and appends results to messages before returning."""
    from smagentic.types import Tool

    calls_made = []

    @Tool.from_function
    def echo(text: str) -> str:
        """Echo text back.

        Args:
            text: The text to echo.
        """
        calls_made.append(text)
        return f"echo:{text}"

    tool_call_response = CompletionResponse(
        message=Message(role="assistant", content=[
            ToolUseBlock(id="t1", name="echo", input={"text": "hello"}),
        ]),
        stop_reason="tool_use",
    )
    provider = make_provider([tool_call_response])
    agent = Agent(config=AgentConfig(provider=provider, system_prompt=""), tools=[echo])

    messages = [Message(role="user", content="go")]
    result, updated_messages = await agent.run_with_history(messages)

    assert calls_made == ["hello"]
    # The updated messages include assistant turn + tool result
    assert any(isinstance(m.content, list) for m in updated_messages)

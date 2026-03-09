"""Integration-style tests using a mock provider."""

from __future__ import annotations

import pytest
from pydantic import PrivateAttr

from smagentic.providers.base import Provider
from smagentic.runner import Runner
from smagentic.types import (
    CompletionResponse,
    Message,
    TextBlock,
    ToolUseBlock,
)
from smagentic.workflow import AgentConfig, State, Workflow


class MockProvider(Provider, key="mock"):
    """Scripted provider: returns pre-defined responses in order."""

    model: str = "mock"
    _responses: list[CompletionResponse] = PrivateAttr(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def complete(self, *, system, messages, tools) -> CompletionResponse:
        r = self._responses[self._index]
        self._index += 1
        return r


def make_provider(responses: list[CompletionResponse]) -> MockProvider:
    p = MockProvider()
    p._responses = responses
    return p


def make_transition_response(to_state: str, message: str, tool_id: str = "t1") -> CompletionResponse:
    return CompletionResponse(
        message=Message(
            role="assistant",
            content=[
                TextBlock(text="Done."),
                ToolUseBlock(id=tool_id, name="transition", input={
                    "to_state": to_state,
                    "message": message,
                }),
            ],
        ),
        stop_reason="tool_use",
    )


@pytest.mark.asyncio
async def test_single_state_to_terminal():
    """One agent transitions directly to a terminal state."""
    provider = make_provider([make_transition_response("done", "Here is the output")])
    wf = Workflow(
        name="test",
        initial_state="work",
        states={
            "work": State(
                transitions=["done"],
                agent=AgentConfig(provider=provider, system_prompt="Do work"),
            ),
            "done": State(terminal=True),
        },
    )
    async with Runner([wf]) as runner:
        result = await runner.run(wf, "Do something")

    assert result.success
    assert result.output == "Here is the output"
    assert result.steps == 1


@pytest.mark.asyncio
async def test_two_agent_handoff():
    """Implementer → reviewer → done."""
    impl_provider = make_provider([make_transition_response("review", "def foo(): return 42", tool_id="t1")])
    review_provider = make_provider([make_transition_response("done", "Approved: def foo(): return 42", tool_id="t2")])

    wf = Workflow(
        name="review",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["review", "done"],
                agent=AgentConfig(provider=impl_provider, system_prompt="Implement"),
            ),
            "review": State(
                transitions=["implement", "done"],
                agent=AgentConfig(provider=review_provider, system_prompt="Review"),
            ),
            "done": State(terminal=True),
        },
    )

    async with Runner([wf]) as runner:
        result = await runner.run(wf, "Write a function")

    assert result.success
    assert "Approved" in result.output
    assert result.steps == 2


@pytest.mark.asyncio
async def test_revision_cycle():
    """Implementer → reviewer rejects → implementer revises → reviewer approves."""
    impl_provider = make_provider([
        make_transition_response("review", "initial code", tool_id="t1"),
        make_transition_response("review", "revised code", tool_id="t3"),
    ])
    review_provider = make_provider([
        make_transition_response("implement", "Please improve error handling", tool_id="t2"),
        make_transition_response("done", "Approved: revised code", tool_id="t4"),
    ])

    wf = Workflow(
        name="review_cycle",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["review", "done"],
                agent=AgentConfig(provider=impl_provider, system_prompt="Implement"),
            ),
            "review": State(
                transitions=["implement", "done"],
                agent=AgentConfig(provider=review_provider, system_prompt="Review"),
            ),
            "done": State(terminal=True),
        },
    )

    async with Runner([wf]) as runner:
        result = await runner.run(wf, "Write a function")

    assert result.success
    assert result.steps == 4  # implement → review → implement → review → done

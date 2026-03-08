"""Integration-style tests using a mock provider."""

from __future__ import annotations

import pytest

from smagentic.runner import Runner
from smagentic.types import (
    CompletionResponse,
    Message,
    TextBlock,
    ToolUseBlock,
)
from smagentic.workflow import AgentConfig, State, Workflow


class MockProvider:
    """Scripted provider: returns pre-defined responses in order."""

    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses = iter(responses)

    async def complete(self, *, system, messages, tools, model) -> CompletionResponse:
        return next(self._responses)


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
    provider = MockProvider([
        make_transition_response("done", "Here is the output"),
    ])
    wf = Workflow(
        name="test",
        initial_state="work",
        states={
            "work": State(
                transitions=["done"],
                agent=AgentConfig(provider=provider, model="mock", system_prompt="Do work"),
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
    impl_provider = MockProvider([
        make_transition_response("review", "def foo(): return 42", tool_id="t1"),
    ])
    review_provider = MockProvider([
        make_transition_response("done", "Approved: def foo(): return 42", tool_id="t2"),
    ])

    wf = Workflow(
        name="review",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["review", "done"],
                agent=AgentConfig(provider=impl_provider, model="mock", system_prompt="Implement"),
            ),
            "review": State(
                transitions=["implement", "done"],
                agent=AgentConfig(provider=review_provider, model="mock", system_prompt="Review"),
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
    impl_provider = MockProvider([
        make_transition_response("review", "initial code", tool_id="t1"),
        make_transition_response("review", "revised code", tool_id="t3"),
    ])
    review_provider = MockProvider([
        make_transition_response("implement", "Please improve error handling", tool_id="t2"),
        make_transition_response("done", "Approved: revised code", tool_id="t4"),
    ])

    wf = Workflow(
        name="review_cycle",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["review", "done"],
                agent=AgentConfig(provider=impl_provider, model="mock", system_prompt="Implement"),
            ),
            "review": State(
                transitions=["implement", "done"],
                agent=AgentConfig(provider=review_provider, model="mock", system_prompt="Review"),
            ),
            "done": State(terminal=True),
        },
    )

    async with Runner([wf]) as runner:
        result = await runner.run(wf, "Write a function")

    assert result.success
    assert result.steps == 4  # implement → review → implement → review → done

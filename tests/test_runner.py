"""Integration-style tests using a mock provider."""

from __future__ import annotations

import pytest
from pydantic import PrivateAttr
from smagentic.fsm import AgentConfig, AgentState, StateMachineWorkflow, TerminalState
from smagentic.providers.base import Provider

from smagentic.runner import Runner
from smagentic.types import CompletionResponse, Message, TextBlock, ToolUseBlock


class MockProvider(Provider, key="mock_runner"):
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


def make_transition_response(
    to_state: str, message: str, tool_id: str = "t1"
) -> CompletionResponse:
    return CompletionResponse(
        message=Message(
            role="assistant",
            content=[
                TextBlock(text="Done."),
                ToolUseBlock(
                    id=tool_id,
                    name="transition",
                    input={
                        "to_state": to_state,
                        "message": message,
                    },
                ),
            ],
        ),
    )


@pytest.mark.asyncio
async def test_single_state_to_terminal():
    provider = make_provider([make_transition_response("done", "Here is the output")])
    wf = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(
                agent_config=AgentConfig(provider=provider, system_prompt="Do work"),
                transitions=["done"],
            ),
            "done": TerminalState(),
        },
    )
    async with Runner([wf]) as runner:
        result = await runner.run(wf, "Do something")

    assert result.success
    assert result.output == "Here is the output"
    assert result.steps == 1


@pytest.mark.asyncio
async def test_two_agent_handoff():
    impl_provider = make_provider(
        [make_transition_response("review", "def foo(): return 42", tool_id="t1")]
    )
    review_provider = make_provider(
        [make_transition_response("done", "Approved: def foo(): return 42", tool_id="t2")]
    )

    wf = StateMachineWorkflow(
        name="review",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent_config=AgentConfig(provider=impl_provider, system_prompt="Implement"),
                transitions=["review", "done"],
            ),
            "review": AgentState(
                agent_config=AgentConfig(provider=review_provider, system_prompt="Review"),
                transitions=["implement", "done"],
            ),
            "done": TerminalState(),
        },
    )

    async with Runner([wf]) as runner:
        result = await runner.run(wf, "Write a function")

    assert result.success
    assert "Approved" in result.output
    assert result.steps == 2


@pytest.mark.asyncio
async def test_revision_cycle():
    impl_provider = make_provider(
        [
            make_transition_response("review", "initial code", tool_id="t1"),
            make_transition_response("review", "revised code", tool_id="t3"),
        ]
    )
    review_provider = make_provider(
        [
            make_transition_response("implement", "Please improve error handling", tool_id="t2"),
            make_transition_response("done", "Approved: revised code", tool_id="t4"),
        ]
    )

    wf = StateMachineWorkflow(
        name="review_cycle",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent_config=AgentConfig(provider=impl_provider, system_prompt="Implement"),
                transitions=["review", "done"],
            ),
            "review": AgentState(
                agent_config=AgentConfig(provider=review_provider, system_prompt="Review"),
                transitions=["implement", "done"],
            ),
            "done": TerminalState(),
        },
    )

    async with Runner([wf]) as runner:
        result = await runner.run(wf, "Write a function")

    assert result.success
    assert result.steps == 4

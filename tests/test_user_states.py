"""Tests for user state pausing and resumption."""

from __future__ import annotations

import pytest
from pydantic import PrivateAttr
from smagentic.fsm import AgentConfig, AgentState, StateMachineWorkflow, TerminalState, UserState
from smagentic.providers.base import Provider

from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.types import CompletionResponse, Message, TextBlock, ToolUseBlock


class MockProvider(Provider, key="mock_user"):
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


def make_transition(to_state: str, message: str, tool_id: str = "t1") -> CompletionResponse:
    return CompletionResponse(
        message=Message(
            role="assistant",
            content=[
                TextBlock(text="OK."),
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


@pytest.fixture
def tmp_store(tmp_path):
    return TaskStore(directory=tmp_path)


@pytest.mark.asyncio
async def test_agent_transitions_to_user_state(tmp_store):
    """Agent can transition to a user state; runner returns pending_input status."""
    provider = make_provider([make_transition("clarify", "What format should the output be?")])
    wf = StateMachineWorkflow(
        name="test",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent_config=AgentConfig(provider=provider, system_prompt="Implement"),
                transitions=["clarify", "done"],
            ),
            "clarify": UserState(transitions=["implement"]),
            "done": TerminalState(),
        },
    )

    async with Runner([wf], store=tmp_store) as runner:
        result = await runner.run(wf, "Build something")

    assert result.status == "pending_input"
    assert result.final_state == "implement"
    assert result.pending_prompt is not None

    pending_list = tmp_store.list_pending()
    assert len(pending_list) == 1
    assert pending_list[0].task_id == result.task_id
    assert pending_list[0].transitions == ["implement"]


@pytest.mark.asyncio
async def test_resume_from_user_state(tmp_store):
    """A task paused at a user state can be resumed with a human reply."""
    first_provider = make_provider([make_transition("clarify", "What language?", tool_id="t1")])
    second_provider = make_provider(
        [make_transition("done", "Here is the Python implementation", tool_id="t2")]
    )

    def make_wf(impl_provider):
        return StateMachineWorkflow(
            name="test",
            initial_state="implement",
            states={
                "implement": AgentState(
                    agent_config=AgentConfig(provider=impl_provider, system_prompt="Implement"),
                    transitions=["clarify", "done"],
                ),
                "clarify": UserState(transitions=["implement"]),
                "done": TerminalState(),
            },
        )

    async with Runner([make_wf(first_provider)], store=tmp_store) as runner:
        result = await runner.run(make_wf(first_provider), "Build something")

    assert result.status == "pending_input"
    pending = tmp_store.load(result.task_id)

    async with Runner([make_wf(second_provider)], store=tmp_store) as runner:
        future = await runner.resume(pending, message="Use Python please", to_state="implement")
        result = await future

    assert result.status == "success"
    assert result.output == "Here is the Python implementation"
    assert not tmp_store.exists(result.task_id)


@pytest.mark.asyncio
async def test_resume_invalid_to_state(tmp_store):
    """Resuming with an invalid to_state raises ValueError."""
    provider = make_provider([make_transition("clarify", "Need more info")])
    wf = StateMachineWorkflow(
        name="test",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent_config=AgentConfig(provider=provider, system_prompt="Implement"),
                transitions=["clarify"],
            ),
            "clarify": UserState(transitions=["implement"]),
        },
    )

    async with Runner([wf], store=tmp_store) as runner:
        result = await runner.run(wf, "Do it")
        assert result.status == "pending_input"

        pending = tmp_store.load(result.task_id)
        with pytest.raises(ValueError, match="not a valid transition"):
            await runner.resume(pending, message="ok", to_state="nonexistent")


@pytest.mark.asyncio
async def test_user_state_clears_from_store_on_resume(tmp_store):
    """The pending entry is deleted from the store when resume is called."""
    provider = make_provider([make_transition("wait", "Question?")])
    after_provider = make_provider([make_transition("done", "Final answer")])

    def make_wf(impl_provider):
        return StateMachineWorkflow(
            name="test",
            initial_state="implement",
            states={
                "implement": AgentState(
                    agent_config=AgentConfig(provider=impl_provider, system_prompt=""),
                    transitions=["wait"],
                ),
                "wait": UserState(transitions=["done"]),
                "done": TerminalState(),
            },
        )

    async with Runner([make_wf(provider)], store=tmp_store) as runner:
        r = await runner.run(make_wf(provider), "go")
    assert tmp_store.exists(r.task_id)

    pending = tmp_store.load(r.task_id)
    async with Runner([make_wf(after_provider)], store=tmp_store) as runner:
        future = await runner.resume(pending, "answer", to_state="done")
        await future

    assert not tmp_store.exists(r.task_id)


def test_pending_task_has_previous_state_fields(tmp_path):
    """PendingTask stores previous_state_name and previous_state_message."""
    from smagentic.queue import TaskStep
    from smagentic.store import PendingTask

    task = TaskStep.new(workflow_name="wf", state_name="clarify", message="go")
    pending = PendingTask.from_task(
        task=task,
        prompt="What next?",
        transitions=["work"],
        previous_state_name="work",
        previous_state_message="I need clarification",
    )
    assert pending.previous_state_name == "work"
    assert pending.previous_state_message == "I need clarification"

"""Tests for user state pausing and resumption."""

from __future__ import annotations

import pytest

from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.types import CompletionResponse, Message, TextBlock, ToolUseBlock
from smagentic.workflow import AgentConfig, State, Workflow


class MockProvider:
    def __init__(self, responses: list[CompletionResponse]) -> None:
        self._responses = iter(responses)

    async def complete(self, *, system, messages, tools, model) -> CompletionResponse:
        return next(self._responses)


def make_transition(to_state: str, message: str, tool_id: str = "t1") -> CompletionResponse:
    return CompletionResponse(
        message=Message(
            role="assistant",
            content=[
                TextBlock(text="OK."),
                ToolUseBlock(id=tool_id, name="transition", input={
                    "to_state": to_state, "message": message,
                }),
            ],
        ),
        stop_reason="tool_use",
    )


@pytest.fixture
def tmp_store(tmp_path):
    return TaskStore(directory=tmp_path)


@pytest.mark.asyncio
async def test_agent_transitions_to_user_state(tmp_store):
    """Agent can transition to a user state; runner returns pending_input status."""
    provider = MockProvider([
        make_transition("clarify", "What format should the output be?"),
    ])
    wf = Workflow(
        name="test",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["clarify", "done"],
                agent=AgentConfig(provider=provider, model="mock", system_prompt="Implement"),
            ),
            "clarify": State(user=True, transitions=["implement"]),
            "done": State(terminal=True),
        },
    )

    async with Runner([wf], store=tmp_store) as runner:
        result = await runner.run(wf, "Build something")

    assert result.status == "pending_input"
    assert result.final_state == "clarify"
    assert result.pending_prompt == "What format should the output be?"

    # Task should be persisted in the store
    pending_list = tmp_store.list_pending()
    assert len(pending_list) == 1
    assert pending_list[0].task_id == result.task_id
    assert pending_list[0].prompt == "What format should the output be?"
    assert pending_list[0].transitions == ["implement"]


@pytest.mark.asyncio
async def test_resume_from_user_state(tmp_store):
    """A task paused at a user state can be resumed with a human reply."""
    # First run: agent asks for clarification
    first_provider = MockProvider([
        make_transition("clarify", "What language?", tool_id="t1"),
    ])
    # Second run (after resume): agent implements then transitions to done
    second_provider = MockProvider([
        make_transition("done", "Here is the Python implementation", tool_id="t2"),
    ])

    wf1 = Workflow(
        name="test",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["clarify", "done"],
                agent=AgentConfig(provider=first_provider, model="mock", system_prompt="Implement"),
            ),
            "clarify": State(user=True, transitions=["implement"]),
            "done": State(terminal=True),
        },
    )

    async with Runner([wf1], store=tmp_store) as runner:
        result = await runner.run(wf1, "Build something")

    assert result.status == "pending_input"
    pending = tmp_store.load(result.task_id)

    # Now resume with a second workflow instance using the second provider
    wf2 = Workflow(
        name="test",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["clarify", "done"],
                agent=AgentConfig(provider=second_provider, model="mock", system_prompt="Implement"),
            ),
            "clarify": State(user=True, transitions=["implement"]),
            "done": State(terminal=True),
        },
    )

    async with Runner([wf2], store=tmp_store) as runner:
        future = await runner.resume(pending, message="Use Python please")
        result = await future

    assert result.status == "success"
    assert result.output == "Here is the Python implementation"
    # step count continues from where it left off
    assert result.steps == 3  # implement(0) → clarify(1) → implement(2) → done(3)

    # Store should be cleared
    assert not tmp_store.exists(result.task_id)


@pytest.mark.asyncio
async def test_resume_invalid_to_state(tmp_store):
    """Resuming with an invalid to_state raises ValueError."""
    provider = MockProvider([
        make_transition("clarify", "Need more info"),
    ])
    wf = Workflow(
        name="test",
        initial_state="implement",
        states={
            "implement": State(
                transitions=["clarify"],
                agent=AgentConfig(provider=provider, model="mock", system_prompt="Implement"),
            ),
            "clarify": State(user=True, transitions=["implement"]),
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
    provider = MockProvider([make_transition("wait", "Question?")])
    after_provider = MockProvider([make_transition("done", "Final answer")])

    def make_wf(impl_provider):
        return Workflow(
            name="test",
            initial_state="implement",
            states={
                "implement": State(
                    transitions=["wait"],
                    agent=AgentConfig(provider=impl_provider, model="mock", system_prompt=""),
                ),
                "wait": State(user=True, transitions=["done"]),
                "done": State(terminal=True),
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

import pytest

from smagentic.agent import Agent
from smagentic.messages import AssistantMessage, TextContent, ToolCall
from smagentic.task import TaskStatus
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState

from .helpers import MockProvider, get_test_config


def make_transition_response(to_state: str, message: str, tool_id: str = "t1") -> AssistantMessage:
    return AssistantMessage(
        content=[
            TextContent(text="Done."),
            ToolCall(
                id=tool_id,
                name="transition",
                kwargs={
                    "to_state": to_state,
                    "message": message,
                },
            ),
        ],
    )


@pytest.mark.asyncio
async def test_single_state_to_terminal():
    provider = MockProvider(responses=[make_transition_response("done", "Here is the output")])
    agent = Agent(provider=provider, system_prompt="be good")
    workflow = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["done"], state_prompt="do work"),
            "done": TerminalState(prompt="done"),
        },
    )
    config = get_test_config(workflows=[workflow], agents=[agent])
    async with config.start_runner() as runner:
        result = await runner.submit_and_wait(workflow.get_initial_step("Do something"))

    assert result.status == TaskStatus.SUCCESS
    assert result.final_step.message == "done"
    assert result.final_step.step == 2
    assert result.final_step.previous.message == "Here is the output"
    assert result.final_step.previous.step == 1


@pytest.mark.asyncio
async def test_revision_cycle():
    impl_provider = MockProvider(
        responses=[
            make_transition_response("review", "initial code", tool_id="t1"),
            make_transition_response("review", "revised code", tool_id="t3"),
        ]
    )
    review_provider = MockProvider(
        responses=[
            make_transition_response("implement", "Please improve error handling", tool_id="t2"),
            make_transition_response("done", "Approved: revised code", tool_id="t4"),
        ]
    )
    impl_agent = Agent(provider=impl_provider, system_prompt="be good")
    review_agent = Agent(provider=review_provider, system_prompt="be bad")
    workflow = StateMachineWorkflow(
        name="review_cycle",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent=impl_agent, state_prompt="implement", transitions=["review", "done"]
            ),
            "review": AgentState(
                agent=review_agent, state_prompt="review", transitions=["implement", "done"]
            ),
            "done": TerminalState(),
        },
    )

    config = get_test_config(workflows=[workflow], agents=[impl_agent, review_agent])
    async with config.start_runner() as runner:
        task = await runner.submit(workflow.get_initial_step("Do something"))
        result = await task

    assert result.status == TaskStatus.SUCCESS
    assert result.final_step.step == 5
    assert result.final_step.previous.message == "Approved: revised code"

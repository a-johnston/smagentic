"""
Classic implementer-reviewer workflow defined in Python.

Usage:
    python examples/code_review.py "Write a Python function that reverses a linked list"
"""

import asyncio
import sys

from smagentic import (
    Agent,
    Runner,
    StopAction,
)
from smagentic.providers import AnthropicProvider
from smagentic.task import TaskStatus
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState

IMPLEMENTER_PROMPT = """\
You are an expert software engineer. Your job is to implement code based on the task description.

When you have produced a complete, working implementation, call transition(to_state="review", message=<your full code + explanation>).
If the reviewer sends back feedback, revise your code accordingly and transition to "review" again.
If you believe the task is impossible or out of scope, call transition(to_state="done", message=<explanation>).
"""

REVIEWER_PROMPT = """\
You are a meticulous code reviewer. You will receive code to review.

Evaluate it for:
- Correctness: does it solve the problem?
- Edge cases: are obvious edge cases handled?
- Clarity: is the code readable?
- Best practices: does it follow Python conventions?

If the code looks good, call transition(to_state="done", message=<approved code + brief summary>).
If it needs changes, call transition(to_state="implement", message=<your specific feedback and suggested improvements>).
"""


def build_workflow() -> StateMachineWorkflow:
    implementer_provider = AnthropicProvider(model="claude-opus-4-6")
    reviewer_provider = AnthropicProvider(model="claude-haiku-4-5-20251001")

    return StateMachineWorkflow(
        name="code_review",
        description="Implementer writes code, reviewer approves or requests changes.",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent=Agent(provider=implementer_provider),
                state_prompt=IMPLEMENTER_PROMPT,
                transitions=["review", "done"],
            ),
            "review": AgentState(
                agent=Agent(provider=reviewer_provider),
                state_prompt=REVIEWER_PROMPT,
                transitions=["implement", "done"],
            ),
            "done": TerminalState(),
        },
    )


async def main(task_message: str) -> None:
    workflow = build_workflow()
    print(f"Task: {task_message}\n")

    result = await Runner().run(workflow, task_message)
    if isinstance(result.last_action, StopAction):
        step = result.last_action.task
        match result.status:
            case TaskStatus.SUCCESS:
                print("=" * 60)
                print(f"Completed in {step.step} steps")
                print("=" * 60)
                print(step.previous.message)
            case TaskStatus.ERROR:
                print(
                    f"Failed: message={step.message!r} exception={step.exception!r}",
                    file=sys.stderr,
                )
                sys.exit(1)
            case _:
                print(f"Unexpected result status: {result.status}", file=sys.stderr)
                sys.exit(1)
    else:
        print(f"Unexpected last action {result.last_action}")
        sys.exit(1)


if __name__ == "__main__":
    task = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Write a Python function that computes fibonacci numbers efficiently"
    )
    asyncio.run(main(task))

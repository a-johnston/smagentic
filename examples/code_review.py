"""
Classic implementer-reviewer workflow defined in Python.

Usage:
    python examples/code_review.py "Write a Python function that reverses a linked list"
"""

import asyncio
import sys

from smagentic import (
    AgentConfig,
    AgentState,
    AnthropicProvider,
    Runner,
    StateMachineWorkflow,
    TerminalState,
)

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
                agent_config=AgentConfig(
                    provider=implementer_provider,
                    system_prompt=IMPLEMENTER_PROMPT,
                ),
                transitions=["review", "done"],
            ),
            "review": AgentState(
                agent_config=AgentConfig(
                    provider=reviewer_provider,
                    system_prompt=REVIEWER_PROMPT,
                ),
                transitions=["implement", "done"],
            ),
            "done": TerminalState(),
        },
    )


async def main(task: str) -> None:
    workflow = build_workflow()
    print(f"Task: {task}\n")

    async with Runner([workflow]) as runner:
        result = await runner.run(workflow, task)

    if result.success:
        print("=" * 60)
        print(f"Completed in {result.steps} steps")
        print("=" * 60)
        print(result.output)
    else:
        print(f"Failed: {result.error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "Write a Python function that computes fibonacci numbers efficiently"
    asyncio.run(main(task))

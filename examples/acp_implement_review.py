"""
Implementer-reviewer workflow where the implementer is backed by claude-agent-acp.

The ACP agent has full Claude Code tool access (file edits, bash, etc.), so it
can make real changes to the working directory rather than just producing text.
The reviewer is a lightweight CommonAgent that checks the output and either
approves or sends the ACP agent back to revise.

Usage:
    python examples/acp_implement_review.py "Add a hello_world() function to examples/scratch.py"

Requirements:
    - node /opt/homebrew/bin/claude-agent-acp must be on PATH / accessible
    - ANTHROPIC_API_KEY must be set in the environment
"""

import asyncio
import sys

from smagentic import AcpAgent, CommonAgent, Runner, StopAction
from smagentic.agents.acp.transport import StdioAcpTransport
from smagentic.providers import AnthropicProvider
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow, TerminalState

# The ACP agent receives the tool preamble automatically; this prompt only needs
# to tell it what role to play and when to call the transition tool.
IMPLEMENTER_PROMPT = """\
You are an expert software engineer with full access to the repository.
Use your tools to implement the requested task — read files, make edits, run
tests, and do whatever is needed to produce a working result.

When you have finished, call the transition tool with:
  to_state="review"
  message=<a concise summary of what you changed and why>

If the reviewer returns feedback, revise your work and call transition(to_state="review") again.
If you determine the task is impossible or out of scope, call transition(to_state="done")
with a brief explanation.
"""

REVIEWER_PROMPT = """\
You are a meticulous code reviewer. You will receive a summary of changes made by
an implementer who had direct access to the repository.

Evaluate the reported changes for:
- Correctness: does the change address the original task?
- Quality: are there obvious issues — broken logic, missing edge cases, style problems?
- Completeness: is anything left unfinished?

If the changes look good, call transition(to_state="done", message=<brief approval summary>).
If revisions are needed, call transition(to_state="implement", message=<specific feedback>).
"""


def build_workflow() -> StateMachineWorkflow:
    acp_agent = AcpAgent(
        name="implementer",
        system_prompt=IMPLEMENTER_PROMPT,
        transport=StdioAcpTransport(command=["node", "/opt/homebrew/bin/claude-agent-acp"]),
    )
    reviewer = CommonAgent(
        name="reviewer",
        system_prompt=REVIEWER_PROMPT,
        provider=AnthropicProvider(model="claude-haiku-4-5-20251001"),
    )

    return StateMachineWorkflow(
        name="acp_implement_review",
        description="ACP agent implements, CommonAgent reviews.",
        initial_state="implement",
        states={
            "implement": AgentState(
                agent=acp_agent,
                state_prompt=IMPLEMENTER_PROMPT,
                transitions=["review", "done"],
            ),
            "review": AgentState(
                agent=reviewer,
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
    if isinstance(result, StopAction):
        step = result.task
        if step.exception:
            print(
                f"Failed: message={step.message!r} exception={step.exception!r}",
                file=sys.stderr,
            )
            sys.exit(1)
        print("=" * 60)
        print(f"Completed in {step.step} steps")
        print("=" * 60)
        print(step.previous.message)
    else:
        print(f"Unexpected action: {result}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    task = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "Create examples/scratch.py containing a hello_world() function that prints 'Hello, world!'"
    )
    asyncio.run(main(task))

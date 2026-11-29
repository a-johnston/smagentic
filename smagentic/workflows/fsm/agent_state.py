import asyncio
import logging
from dataclasses import dataclass
from typing import ClassVar

from smagentic.context import get_app_context
from smagentic.environments import ContainerKey, Environment
from smagentic.nodes import Node
from smagentic.store import ContainerRecord
from smagentic.task import PendingTaskStep, Revision, Task, TaskStep
from smagentic.tools import Tool
from smagentic.workflows.fsm.control import (
    Placed,
    TransitionCall,
    make_spawn_tool,
    make_state_tool,
    make_transition_tool,
)
from smagentic.workflows.fsm.prompts import render_entry
from smagentic.workflows.fsm.states import State

log = logging.getLogger(__name__)

HINT = "You did not call transition. Commit your work and call transition exactly once."


def _task_message(task: Task) -> str:
    step: TaskStep = task.step
    while step.maybe_previous is not None:
        step = step.maybe_previous
    return getattr(step, "message", "")


@dataclass
class _Placed:
    environment: Environment
    record: ContainerRecord


async def _place(node: Placed, revision: Revision) -> str:
    """Make `revision` available in the node's container; return the name it has there."""
    if revision.source == node.record.instance:
        try:
            if await node.environment.resolve(node.record, revision.name) == revision.id:
                return revision.name
        except Exception:
            log.debug("Branch %s moved or is gone in %s", revision.name, revision.source)
    return await node.environment.import_revision(node.record, revision)


class AgentState(State):
    """A node run by a coding agent in a container, over ACP. The agent works from the step's
    start revision and ends the node by calling `transition` with a clean, committed branch."""

    MAX_HINTS: ClassVar[int] = 3

    agent: str
    environment: str
    transitions: list[str]
    role: str | None = None
    """States sharing a role share a container and conversation. Defaults to the state name."""
    fresh: bool = False
    """Give every entry a new container and conversation."""
    timeout: float | None = None
    """Seconds an entry may take, reminders included, before the step fails. None: no limit."""

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: Task[PendingTaskStep]) -> Task:
        app = get_app_context()
        if app.nodes is None:
            raise RuntimeError("AgentState needs a node manager (AppContext.nodes)")
        if self.agent not in app.agents:
            raise ValueError(f"Unknown agent {self.agent!r}")
        step = task.step
        key = ContainerKey(task.task_id, self.environment, self.role or step.state_name)
        start_name: str | None = None
        imports: list[tuple[str, Revision]] = []

        async def tools(environment: Environment, record: ContainerRecord) -> list[Tool]:
            # Runs before the session opens: harnesses only list tools when a session starts.
            nonlocal start_name, imports
            placed = _Placed(environment, record)
            if step.start is not None:
                start_name = await _place(placed, step.start)
            imports = [(await _place(placed, revision), revision) for revision in step.imports]

            async def spawn(workflow_name: str, message: str, branch: str | None) -> str:
                base = step.start
                if branch is not None:
                    base = await environment.export(record, branch)
                child_id = await app.run_workflow(
                    workflow_name, message, parent_task=task, base=base
                )
                return f"Spawned workflow {workflow_name!r} as task {child_id}"

            # The same tools, schemas and descriptions in every state; only handlers differ.
            return [
                make_transition_tool(self.transitions, placed, step.start, start_name),
                make_state_tool(
                    step.state_name, self.prompt, self.transitions, start_name, step.start
                ),
                make_spawn_tool(spawn),
            ]

        node = await app.nodes.enter(key, app.agents[self.agent], fresh=self.fresh, tools=tools)
        node.tools.take_exits()  # Drop anything left over from an earlier entry.

        prompt = render_entry(
            self.prompt,
            task_message=_task_message(task),
            incoming=step.previous.message if step.maybe_previous is not None else "",
            start_name=start_name,
            start=step.start,
            imports=imports,
            spawn_results=step.spawn_results,
            spawned=list(step.spawned_task_ids),
            replaced=node.replaced,
            transitions=self.transitions,
            full=node.new_conversation,
            instructions=node.new_conversation or node.state_name != step.state_name,
        )
        node.state_name = step.state_name

        try:
            async with asyncio.timeout(self.timeout):
                call = await self._run(node, prompt)
        except TimeoutError:
            # The failed task's sessions are closed, which ends the turn in the harness.
            raise RuntimeError(f"agent did not transition within {self.timeout:g}s") from None
        finalized = step.finalize(call.message, produced=call.produced)
        next_task = task.with_step(finalized.next_step(call.to_state))
        return next_task.update_context(**call.context_updates)

    async def _run(self, node: Node, prompt: str) -> TransitionCall:
        hints = 0
        while True:
            await node.session.prompt(prompt)
            for result in node.tools.take_exits():
                if isinstance(result.result, TransitionCall):
                    return result.result
            if hints >= self.MAX_HINTS:
                raise RuntimeError(f"agent did not transition after {hints} reminders")
            hints += 1
            prompt = HINT

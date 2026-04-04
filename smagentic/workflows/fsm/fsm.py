import logging
from typing import Annotated, Any

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.context import get_runner_context
from smagentic.queue import PendingTaskStep
from smagentic.task import FinalizedTaskStep, InitialTaskStep
from smagentic.workflows.fsm.agent_state import AgentState
from smagentic.workflows.fsm.states import State, UserState
from smagentic.workflows.workflow import ScratchDir, Workflow

log = logging.getLogger(__name__)


class StateMachineWorkflow(Workflow):
    initial_state: str
    states: Annotated[dict[str, State], State.meta_from_key(update_key=True)]

    def model_post_init(self, _context: Any) -> None:
        if self.initial_state not in self.states:
            msg = f"initial_state '{self.initial_state}' not found in states: {sorted(self.states)}"
            raise ValueError(msg)
        for state_name, state in self.states.items():
            for target in state.get_transitions():
                if target not in self.states:
                    msg = f"State '{state_name}' has transition to unknown state '{target}'"
                    raise ValueError(msg)

    def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
        pending = step.next_task(self.initial_state)
        scratch_path = self.setup_scratch(step.task_id)
        if scratch_path is not None:
            pending.context_put_instance(ScratchDir, ScratchDir(path=str(scratch_path)))
        return pending

    async def process_step(self, step: PendingTaskStep) -> Action:
        if step.workflow_name != self.name:
            raise ValueError(f"Mismatched workflow names {step.workflow_name} != {self.name}")
        if step.state_name not in self.states:
            raise ValueError(f"State {step.state_name} not defined in workflow {self.name}")

        state = self.states[step.state_name]
        spawned_steps: list[PendingTaskStep] = []
        runner_ctx = get_runner_context()

        if isinstance(state, AgentState) and runner_ctx and runner_ctx.workflows:
            result = await state.execute(step, spawned_steps=spawned_steps)
        else:
            result = await state.execute(step)

        if isinstance(result, Action):
            return result

        next_step = result
        next_state = self.states[next_step.state_name]

        if isinstance(next_step, FinalizedTaskStep):
            return StopAction(task=next_step)
        elif isinstance(next_state, UserState):
            return PendingAction(
                task=next_step, prompt=next_state.prompt, transitions=next_state.transitions
            )
        else:
            return NextAction(task=next_step, spawned_steps=spawned_steps)

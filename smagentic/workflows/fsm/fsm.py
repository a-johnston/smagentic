import logging
from typing import Annotated, Any

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.queue import PendingTaskStep
from smagentic.task import FinalizedTaskStep, InitialTaskStep
from smagentic.workflows.fsm.states import State, UserState
from smagentic.workflows.workflow import Workflow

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

    def get_initial_step(
        self, message: str, context: dict[str, Any] | None = None
    ) -> PendingTaskStep:
        return InitialTaskStep.create(self.name, message).next_task(self.initial_state)

    async def process_step(self, step: PendingTaskStep) -> Action:
        if step.workflow_name != self.name:
            raise ValueError(f"Mismatched workflow names {step.workflow_name} != {self.name}")
        if step.state_name not in self.states:
            raise ValueError(f"State {step.state_name} not defined in workflow {self.name}")

        state = self.states[step.state_name]
        next_step = await state.execute(step)
        next_state = self.states[next_step.state_name]

        if isinstance(next_step, FinalizedTaskStep):
            return StopAction(task=next_step)
        elif isinstance(next_state, UserState):
            return PendingAction(
                task=next_step, prompt=next_state.prompt, transitions=next_state.transitions
            )
        else:
            # TODO: Populate and do something with spawns
            return NextAction(task=next_step)

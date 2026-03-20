import logging
from typing import Any

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.queue import TaskStep
from smagentic.task import FinalizedTaskStep
from smagentic.workflows.fsm.states import State, UserState
from smagentic.workflows.workflow import Workflow

log = logging.getLogger(__name__)


class StateMachineWorkflow(Workflow):
    initial_state: str
    states: dict[str, State]

    def model_post_init(self, __context: Any) -> None:
        self._validate()

    def _validate(self) -> None:
        if self.initial_state not in self.states:
            msg = f"initial_state '{self.initial_state}' not found in states: {sorted(self.states)}"
            raise ValueError(msg)
        for state_name, state in self.states.items():
            for target in state.get_transitions():
                if target not in self.states:
                    msg = f"State '{state_name}' has transition to unknown state '{target}'"
                    raise ValueError(msg)

    def initial_step(self, message: str, context: dict[str, Any]) -> TaskStep:
        return FinalizedTaskStep(
            workflow_name=self.name,
            state_name="",
            message=message,
            context=context,
        ).next_task(self.initial_state)

    async def process_task(self, task: TaskStep) -> Action:
        if task.workflow_name != self.name:
            raise ValueError(f"Mismatched workflow names {task.workflow_name} != {self.name}")
        if task.state_name not in self.states:
            raise ValueError(f"State {task.state_name} not defined in workflow {self.name}")

        state = self.states[task.state_name]
        next_step = await state.execute(task)
        next_state = self.states[next_step.state_name]

        if isinstance(next_step, FinalizedTaskStep):
            return StopAction(task=next_step)
        elif isinstance(next_state, UserState):
            return PendingAction(task=next_step, transitions=next_state.transitions)
        else:
            # TODO: Populate and do something with spawns
            return NextAction(task=next_step)

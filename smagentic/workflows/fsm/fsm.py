import logging
from typing import Annotated, Any

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, Task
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

    def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
        return step.next_step(self.initial_state)

    async def process_step(self, task: Task[PendingTaskStep]) -> Action:
        if task.workflow_name != self.name:
            raise ValueError(f"Mismatched workflow names {task.workflow_name} != {self.name}")
        if not (state := self.states.get(task.step.state_name)):
            raise ValueError(f"State {task.step.state_name} not defined in workflow {self.name}")

        try:
            next_task = await state.execute(task)
        except Exception as exc:
            log.exception("[%s] State %s failed", task.task_id, task.step.state_name)
            failed = task.step.finalize(str(exc), exception=exc)
            return StopAction(task=task.with_step(failed))

        if isinstance(next_task.step, FinalizedTaskStep):
            return StopAction(task=next_task.cast(FinalizedTaskStep))
        next_state = self.states[next_task.step.state_name]
        if isinstance(next_state, UserState):
            return PendingAction(
                task=next_task.cast(PendingTaskStep),
                prompt=next_state.prompt,
                transitions=next_state.transitions,
            )
        return NextAction(task=next_task.cast(PendingTaskStep))

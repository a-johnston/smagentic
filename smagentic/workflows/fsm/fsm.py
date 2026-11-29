import logging
from collections.abc import Collection
from typing import Annotated, Any

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, Task
from smagentic.workflows.fsm.agent_state import AgentState
from smagentic.workflows.fsm.states import MethodState, State, UserState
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
        if isinstance(state, UserState):
            # Reached through the runner only to wait for children first; now it pauses.
            return PendingAction(task=task, prompt=state.prompt, transitions=state.transitions)

        try:
            next_task = await state.execute(task)
        except Exception as exc:
            log.exception("[%s] State %s failed", task.task_id, task.step.state_name)
            failed = task.step.finalize(str(exc), exception=exc)
            return StopAction(task=task.with_step(failed))

        if isinstance(next_task.step, FinalizedTaskStep):
            return StopAction(task=next_task.cast(FinalizedTaskStep))
        return self.submitted_action(next_task.cast(PendingTaskStep))

    def submitted_action(self, task: Task[PendingTaskStep]) -> Action:
        state = self.states.get(task.step.state_name)
        # A user state that follows spawned children is queued like any other step, so the
        # runner waits for them (and records their results) before it pauses.
        if isinstance(state, UserState) and not task.step.dependencies:
            return PendingAction(task=task, prompt=state.prompt, transitions=state.transitions)
        return NextAction(task=task)

    def apply_reply(
        self, task: Task[PendingTaskStep], transition: str | None, message: str
    ) -> Task[PendingTaskStep]:
        state = self.states.get(task.step.state_name)
        if not isinstance(state, UserState):
            raise ValueError(f"State {task.step.state_name!r} is not a user state")
        if transition is None:
            if len(state.transitions) != 1:
                raise ValueError(f"Choose a transition: {', '.join(state.transitions)}")
            transition = state.transitions[0]
        return state.apply_user_input(task, transition, message)

    def _environments_by_state(self) -> list[tuple[str, str]]:
        """(state, environment) for every state that names one, the initial state first."""
        ordered = sorted(self.states.items(), key=lambda item: item[0] != self.initial_state)
        return [
            (name, state.environment)
            for name, state in ordered
            if isinstance(state, AgentState | MethodState) and state.environment is not None
        ]

    def environment_names(self) -> list[str]:
        return list(dict.fromkeys(env for _, env in self._environments_by_state()))

    def check_references(self, agents: Collection[str], environments: Collection[str]) -> None:
        """States must name known agents and environments, and states sharing a role (and so a
        container and conversation) must share an agent and environment."""
        roles: dict[str, tuple[str, str]] = {}
        for state_name, state in self.states.items():
            where = f"workflow {self.name!r} state {state_name!r}"
            if isinstance(state, AgentState) and state.agent not in agents:
                raise ValueError(f"{where}: unknown agent {state.agent!r}; known: {sorted(agents)}")
            environment = state.environment if isinstance(state, AgentState | MethodState) else None
            if environment is not None and environment not in environments:
                raise ValueError(
                    f"{where}: unknown environment {environment!r}; known: {sorted(environments)}"
                )
            if not isinstance(state, AgentState):
                continue
            role = state.role or state_name
            if roles.setdefault(role, (state.agent, state.environment)) != (
                state.agent,
                state.environment,
            ):
                raise ValueError(
                    f"workflow {self.name!r}: role {role!r} is shared by states with"
                    " different agents or environments"
                )

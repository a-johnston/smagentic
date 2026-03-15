import pytest
from smagentic.fsm import AgentConfig, AgentState, StateMachineWorkflow, TerminalState, UserState
from smagentic.workflow import Workflow


def test_smw_validates_initial_state():
    with pytest.raises(ValueError, match="initial_state"):
        StateMachineWorkflow(
            name="test",
            initial_state="missing",
            states={"done": TerminalState()},
        )


def test_smw_validates_transition_targets():
    # Validation catches unknown transition targets
    from smagentic.providers.base import Provider
    from pydantic import PrivateAttr
    from smagentic.types import CompletionResponse

    class DummyProvider(Provider, key="dummy_workflow_test"):
        model: str = "dummy"
        async def complete(self, *, system, messages, tools) -> CompletionResponse: ...

    config = AgentConfig(provider=DummyProvider(), system_prompt="")
    with pytest.raises(ValueError, match="unknown state"):
        StateMachineWorkflow(
            name="test",
            initial_state="work",
            states={
                "work": AgentState(agent_config=config, transitions=["nonexistent"]),
            },
        )


def test_terminal_state_replaces_state_terminal_true():
    """TerminalState replaces the old State(terminal=True) pattern."""
    t = TerminalState()
    assert t is not None


def test_workflow_is_abstract_base():
    """Workflow is the abstract base class (previously WorkflowBase)."""
    assert hasattr(Workflow, '__abstractmethods__')
    assert {'initial_action', 'next', 'execute_state'} == set(Workflow.__abstractmethods__)

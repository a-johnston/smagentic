from pathlib import Path

from smagentic.agent import CommonAgent
from smagentic.config import Config
from smagentic.providers import AnthropicProvider, OllamaProvider, Provider
from smagentic.workflows import StateMachineWorkflow
from smagentic.workflows.fsm import AgentState, TerminalState, UserState


def _check_agents(config: Config, expected_provider: type[Provider]) -> None:
    assert set(config.agents) == {"implementer", "reviewer"}
    implementer = config.agents["implementer"]
    reviewer = config.agents["reviewer"]
    assert isinstance(implementer, CommonAgent)
    assert isinstance(reviewer, CommonAgent)
    assert isinstance(implementer.provider, expected_provider)
    assert isinstance(reviewer.provider, expected_provider)


def test_code_review():
    config = Config.load(Path(__file__).parent.parent / "examples/code_review.yaml")
    _check_agents(config, AnthropicProvider)
    assert len(config.workflows) == 1
    workflow = config.get_workflow("code_review")
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)


def test_interactive_code_review():
    config = Config.load(Path(__file__).parent.parent / "examples/code_review_interactive.yaml")
    _check_agents(config, AnthropicProvider)
    assert len(config.workflows) == 1
    workflow = config.get_workflow("code_review_interactive")
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done", "clarify"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["clarify"], UserState)
    assert isinstance(workflow.states["done"], TerminalState)


def test_ollama_code_review():
    config = Config.load(Path(__file__).parent.parent / "examples/ollama_workflow.yaml")
    _check_agents(config, OllamaProvider)
    assert len(config.workflows) == 1
    workflow = config.get_workflow("local_review")
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)

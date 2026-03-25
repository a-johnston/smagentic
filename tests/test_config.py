from pathlib import Path

from smagentic.config import Config
from smagentic.providers import AnthropicProvider, OllamaProvider
from smagentic.workflows import StateMachineWorkflow
from smagentic.workflows.fsm import AgentState, TerminalState, UserState


def test_code_review():
    config = Config.load(Path(__file__).parent.parent / "examples/code_review.yaml")
    assert set(config.agents) == {"implementer", "reviewer"}
    assert isinstance(config.agents["implementer"].provider, AnthropicProvider)
    assert isinstance(config.agents["reviewer"].provider, AnthropicProvider)
    assert len(config.workflows) == 1
    workflow = config.get_workflow("code_review")
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)


def test_interactive_code_review():
    config = Config.load(Path(__file__).parent.parent / "examples/code_review_interactive.yaml")
    assert set(config.agents) == {"implementer", "reviewer"}
    assert isinstance(config.agents["implementer"].provider, AnthropicProvider)
    assert isinstance(config.agents["reviewer"].provider, AnthropicProvider)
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
    assert set(config.agents) == {"implementer", "reviewer"}
    assert isinstance(config.agents["implementer"].provider, OllamaProvider)
    assert isinstance(config.agents["reviewer"].provider, OllamaProvider)
    assert len(config.workflows) == 1
    workflow = config.get_workflow("local_review")
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)

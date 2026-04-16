from pathlib import Path

from smagentic.agents import CommonAgent
from smagentic.agents.acp.acp_agent import AcpAgent
from smagentic.config import Config
from smagentic.providers import AnthropicProvider, OllamaProvider, Provider
from smagentic.toolboxes.lsp import LspToolbox
from smagentic.toolboxes.mcp import McpToolbox, StdioMcpTransport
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
    workflow = config.workflows["code_review"]
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)


def test_interactive_code_review():
    config = Config.load(Path(__file__).parent.parent / "examples/code_review_interactive.yaml")
    _check_agents(config, AnthropicProvider)
    assert len(config.workflows) == 1
    workflow = config.workflows["code_review_interactive"]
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
    workflow = config.workflows["local_review"]
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)


def test_acp_implement_review():
    config = Config.load(Path(__file__).parent.parent / "examples/acp_implement_review.yaml")
    assert "acp:implementer" in config.agents
    assert "reviewer" in config.agents
    assert isinstance(config.agents["acp:implementer"], AcpAgent)
    assert isinstance(config.agents["reviewer"], CommonAgent)

    assert "acp_implement_review" in config.workflows
    workflow = config.workflows["acp_implement_review"]
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "review", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["review"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)


def test_lsp_toolbox():
    config = Config.load(Path(__file__).parent.parent / "examples/lsp_toolbox.yaml")

    # Toolbox
    assert "code-nav" in config.toolboxes
    tb = config.toolboxes["code-nav"]
    assert isinstance(tb, LspToolbox)
    assert tb.language == "python"
    assert tb.repository_root == "."
    assert tb.default_open is True

    # Agent references toolbox
    assert "developer" in config.agents
    agent = config.agents["developer"]
    assert isinstance(agent, CommonAgent)
    assert len(agent.toolboxes) == 1

    # Workflow
    assert "lsp_demo" in config.workflows
    workflow = config.workflows["lsp_demo"]
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"develop", "done"}
    assert isinstance(workflow.states["develop"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)


def test_mcp_toolbox():
    config = Config.load(Path(__file__).parent.parent / "examples/mcp_toolbox.yaml")

    # Toolboxes
    assert set(config.toolboxes) == {"filesystem", "github"}
    for name in ("filesystem", "github"):
        tb = config.toolboxes[name]
        assert isinstance(tb, McpToolbox)
        assert isinstance(tb.transport, StdioMcpTransport)
    assert config.toolboxes["filesystem"].default_open is True
    assert config.toolboxes["github"].default_open is False

    # Agent references toolboxes
    assert "implementer" in config.agents
    agent = config.agents["implementer"]
    assert isinstance(agent, CommonAgent)
    assert len(agent.toolboxes) == 2

    # Workflow
    assert "mcp_demo" in config.workflows
    workflow = config.workflows["mcp_demo"]
    assert isinstance(workflow, StateMachineWorkflow)
    assert set(workflow.states) == {"implement", "done"}
    assert isinstance(workflow.states["implement"], AgentState)
    assert isinstance(workflow.states["done"], TerminalState)

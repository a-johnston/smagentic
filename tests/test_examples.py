from pathlib import Path

import pytest

from smagentic.config import Config
from smagentic.environments import DevboxEnvironment
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow

EXAMPLES = Path(__file__).parent.parent / "examples"


def test_implement_review_approve_loads(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("PROJECT", str(tmp_path))
    config = Config.load(EXAMPLES / "implement_review_approve.yaml")
    env = config.environments["work"]
    assert isinstance(env, DevboxEnvironment)
    assert env.project == tmp_path
    workflow = config.workflows["implement_review_approve"]
    assert isinstance(workflow, StateMachineWorkflow)
    review = workflow.states["review"]
    assert isinstance(review, AgentState)
    assert review.get_transitions() == ["implement", "approve"]
    assert config.agents["implementer"].harness == "pi"
    assert config.agents["reviewer"].harness == "claude"

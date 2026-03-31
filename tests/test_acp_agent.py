import pytest
from pydantic import ValidationError

from smagentic.acp_agent import AcpAgent


def test_acp_agent_requires_agent_name():
    with pytest.raises((ValueError, ValidationError)):
        AcpAgent(name="a", agent_name="")


def test_acp_agent_constructs_with_url():
    agent = AcpAgent(name="a", agent_name="my-agent", url="http://localhost:8000")
    assert agent.agent_name == "my-agent"
    assert agent.url == "http://localhost:8000"
    assert agent.command is None


def test_acp_agent_constructs_with_command():
    agent = AcpAgent(name="a", agent_name="my-agent", command=["python", "agent.py"])
    assert agent.command == ["python", "agent.py"]
    assert agent.url == "http://localhost:8000"  # default


def test_acp_agent_type_discriminator():
    dump = AcpAgent(name="a", agent_name="x").model_dump()
    assert dump["type"] == "acp"

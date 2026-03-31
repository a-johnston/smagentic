import pytest
from pydantic import ValidationError

from smagentic.acp_agent import AcpAgent, _build_tool_preamble, _format_messages
from smagentic.messages import (
    AssistantMessage,
    TextContent,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.tool import Tool


def test_acp_agent_requires_agent_name():
    with pytest.raises(ValidationError):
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


def _make_transition_tool() -> Tool:
    def transition(state: str) -> str:
        """Transition the workflow to the named state.

        Args:
            state: The target state name.
        """
        return state

    return Tool.from_function(transition, return_to_workflow=True)


def test_format_messages_user_message():
    msgs = [UserMessage(message="Hello")]
    assert _format_messages(msgs) == "User: Hello"


def test_format_messages_with_prefix():
    msgs = [UserMessage(message="Hi")]
    result = _format_messages(msgs, prefix="SYSTEM")
    assert result == "SYSTEM\n\nUser: Hi"


def test_format_messages_assistant_message():
    msgs = [AssistantMessage(content=[TextContent(text="Sure")])]
    assert _format_messages(msgs) == "Assistant: Sure"


def test_format_messages_tool_message():
    call = ToolCall(id="t1", name="echo", kwargs={"text": "hi"})
    result = ToolResult(tool_call=call, result="hi")
    msgs = [ToolMessage(tool_results=[result])]
    assert _format_messages(msgs) == "Tool result (echo): hi"


def test_format_messages_skips_empty_assistant():
    msgs = [AssistantMessage()]
    assert _format_messages(msgs) == ""


def test_build_tool_preamble_empty():
    assert _build_tool_preamble([]) == ""


def test_build_tool_preamble_lists_tools():
    tool = _make_transition_tool()
    preamble = _build_tool_preamble([tool])
    assert "TOOL_CALL:" in preamble
    assert "transition" in preamble
    assert "state" in preamble

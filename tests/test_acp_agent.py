import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import ValidationError

from smagentic.acp_agent import (
    AcpAgent,
    _build_tool_preamble,
    _format_messages,
    _parse_tool_call_line,
)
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


def test_parse_tool_call_no_match():
    assert _parse_tool_call_line("Just some text") is None


def test_parse_tool_call_empty():
    assert _parse_tool_call_line("") is None


def test_parse_tool_call_valid():
    result = _parse_tool_call_line('TOOL_CALL: transition({"state": "done"})')
    assert result == ("transition", {"state": "done"})


def test_parse_tool_call_with_surrounding_text():
    text = 'I think we should move on.\nTOOL_CALL: transition({"state": "review"})\nThat is all.'
    result = _parse_tool_call_line(text)
    assert result == ("transition", {"state": "review"})


def test_parse_tool_call_malformed_json():
    result = _parse_tool_call_line("TOOL_CALL: transition({bad json})")
    assert result is None


def test_parse_tool_call_nested_args():
    result = _parse_tool_call_line('TOOL_CALL: foo({"a": {"b": 1}})')
    assert result == ("foo", {"a": {"b": 1}})


def _make_mock_client(session_client=None):
    """Returns a mock acp_sdk Client with async lifecycle methods."""
    mock_client = MagicMock()
    mock_client.__aenter__ = AsyncMock(return_value=mock_client)
    mock_client.__aexit__ = AsyncMock(return_value=None)
    mock_client.session = MagicMock(return_value=session_client or MagicMock())
    return mock_client


@pytest.mark.asyncio
async def test_ensure_connected_creates_client_and_session():
    mock_client = _make_mock_client()

    with patch("smagentic.acp_agent.Client", return_value=mock_client) as MockClient:
        agent = AcpAgent(name="a", agent_name="bot", url="http://localhost:9000")
        await agent._ensure_connected()

    MockClient.assert_called_once_with(base_url="http://localhost:9000")
    mock_client.__aenter__.assert_awaited_once()
    mock_client.session.assert_called_once()
    assert agent._session_client is not None


@pytest.mark.asyncio
async def test_ensure_connected_is_idempotent():
    mock_client = _make_mock_client()

    with patch("smagentic.acp_agent.Client", return_value=mock_client):
        agent = AcpAgent(name="a", agent_name="bot")
        await agent._ensure_connected()
        await agent._ensure_connected()  # second call

    assert mock_client.__aenter__.await_count == 1  # only called once


@pytest.mark.asyncio
async def test_ensure_connected_spawns_process_when_command_set():
    mock_client = _make_mock_client()
    mock_process = MagicMock()

    with (
        patch("smagentic.acp_agent.Client", return_value=mock_client),
        patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_spawn,
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        agent = AcpAgent(name="a", agent_name="bot", command=["python", "agent.py"])
        await agent._ensure_connected()

    mock_spawn.assert_called_once_with(
        "python",
        "agent.py",
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    assert agent._process is mock_process


@pytest.mark.asyncio
async def test_close_exits_client_and_terminates_process():
    mock_client = _make_mock_client()
    mock_process = AsyncMock()
    mock_process.wait = AsyncMock()

    with (
        patch("smagentic.acp_agent.Client", return_value=mock_client),
        patch("asyncio.create_subprocess_exec", return_value=mock_process),
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        agent = AcpAgent(name="a", agent_name="bot", command=["python", "agent.py"])
        await agent._ensure_connected()
        await agent.close()

    mock_client.__aexit__.assert_awaited_once_with(None, None, None)
    mock_process.terminate.assert_called_once()
    assert agent._client is None
    assert agent._session_client is None
    assert agent._process is None


@pytest.mark.asyncio
async def test_close_without_process_is_safe():
    mock_client = _make_mock_client()

    with patch("smagentic.acp_agent.Client", return_value=mock_client):
        agent = AcpAgent(name="a", agent_name="bot", url="http://localhost:8000")
        await agent._ensure_connected()
        await agent.close()

    mock_client.__aexit__.assert_awaited_once()
    # No exception raised

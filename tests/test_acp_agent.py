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
        AcpAgent()


def test_acp_agent_constructs_with_url():
    agent = AcpAgent(name="a", acp_agent_name="my-agent", url="http://localhost:8000")
    assert agent.acp_agent_name == "my-agent"
    assert agent.url == "http://localhost:8000"
    assert agent.command is None


def test_acp_agent_defaults_acp_agent_name_to_name():
    agent = AcpAgent(name="my-agent")
    assert agent.acp_agent_name == "my-agent"


def test_acp_agent_constructs_with_command():
    agent = AcpAgent(name="a", acp_agent_name="my-agent", command=["python", "agent.py"])
    assert agent.command == ["python", "agent.py"]
    assert agent.url == "http://localhost:8000"  # default


def test_acp_agent_type_discriminator():
    dump = AcpAgent(name="a").model_dump()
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
        agent = AcpAgent(name="a", acp_agent_name="bot", url="http://localhost:9000")
        await agent._ensure_connected()

    MockClient.assert_called_once_with(base_url="http://localhost:9000")
    mock_client.__aenter__.assert_awaited_once()
    mock_client.session.assert_called_once()
    assert agent._session_client is not None


@pytest.mark.asyncio
async def test_ensure_connected_is_idempotent():
    mock_client = _make_mock_client()

    with patch("smagentic.acp_agent.Client", return_value=mock_client):
        agent = AcpAgent(name="a")
        await agent._ensure_connected()
        await agent._ensure_connected()  # second call

    assert mock_client.__aenter__.await_count == 1  # only called once


def _make_mock_writer() -> MagicMock:
    writer = MagicMock()
    writer.close = MagicMock()
    writer.wait_closed = AsyncMock()
    return writer


@pytest.mark.asyncio
async def test_ensure_connected_spawns_process_when_command_set():
    mock_client = _make_mock_client()
    mock_process = MagicMock()
    mock_writer = _make_mock_writer()

    with (
        patch("smagentic.acp_agent.Client", return_value=mock_client),
        patch("asyncio.create_subprocess_exec", return_value=mock_process) as mock_spawn,
        patch(
            "asyncio.open_connection",
            new_callable=AsyncMock,
            return_value=(MagicMock(), mock_writer),
        ),
    ):
        agent = AcpAgent(name="a", acp_agent_name="bot", command=["python", "agent.py"])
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
    mock_process = MagicMock()
    mock_process.wait = AsyncMock()
    mock_writer = _make_mock_writer()

    with (
        patch("smagentic.acp_agent.Client", return_value=mock_client),
        patch("asyncio.create_subprocess_exec", return_value=mock_process),
        patch(
            "asyncio.open_connection",
            new_callable=AsyncMock,
            return_value=(MagicMock(), mock_writer),
        ),
    ):
        agent = AcpAgent(name="a", acp_agent_name="bot", command=["python", "agent.py"])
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
        agent = AcpAgent(name="a", acp_agent_name="bot", url="http://localhost:8000")
        await agent._ensure_connected()
        await agent.close()

    mock_client.__aexit__.assert_awaited_once()
    # No exception raised


@pytest.mark.asyncio
async def test_wait_for_server_raises_timeout_when_server_unavailable():
    agent = AcpAgent(name="a", startup_timeout=0.1)
    with (
        patch("asyncio.open_connection", side_effect=OSError("refused")),
        pytest.raises(TimeoutError, match="did not become ready"),
    ):
        await agent._wait_for_server()


def _make_acp_run(text: str) -> MagicMock:
    """Build a mock acp Run with a single text output."""
    mock_output = MagicMock()
    mock_output.__str__ = lambda self: text
    mock_run = MagicMock()
    mock_run.output = [mock_output]
    mock_run.raise_for_status = MagicMock()
    return mock_run


def _make_agent_with_mock_session(mock_session_client) -> AcpAgent:
    """Create an AcpAgent whose _session_client is pre-set (skips _ensure_connected)."""
    agent = AcpAgent(name="bot")
    agent._session_client = mock_session_client
    return agent


@pytest.mark.asyncio
async def test_call_no_tool_call_returns_message_and_empty_list():
    mock_run = _make_acp_run("Hello, I am an ACP agent.")
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(return_value=mock_run)

    agent = _make_agent_with_mock_session(mock_session)
    messages = [UserMessage(message="Hi")]

    response, results = await agent.call(messages)  # type: ignore

    assert isinstance(response, AssistantMessage)
    assert results == []
    assert len(messages) == 2  # UserMessage + AssistantMessage appended


@pytest.mark.asyncio
async def test_call_tool_call_returns_tool_result():
    mock_run = _make_acp_run('Transitioning.\nTOOL_CALL: transition({"state": "done"})')
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(return_value=mock_run)

    def transition(state: str) -> str:
        return state

    transition_tool = Tool.from_function(transition, return_to_workflow=True)

    agent = _make_agent_with_mock_session(mock_session)
    messages = [UserMessage(message="proceed")]

    response, results = await agent.call(messages, transition_tool)  # type: ignore

    assert len(results) == 1
    assert results[0].return_to_workflow is True
    assert results[0].tool_call.name == "transition"
    assert results[0].tool_call.kwargs == {"state": "done"}


@pytest.mark.asyncio
async def test_call_unknown_tool_returns_error_result():
    mock_run = _make_acp_run('TOOL_CALL: nonexistent({"x": 1})')
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(return_value=mock_run)

    agent = _make_agent_with_mock_session(mock_session)
    messages = [UserMessage(message="go")]

    response, results = await agent.call(messages)  # type: ignore

    assert len(results) == 1
    assert results[0].is_error is True
    assert "nonexistent" in results[0].result


@pytest.mark.asyncio
async def test_call_resets_session_on_error():
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(side_effect=RuntimeError("connection reset"))

    agent = _make_agent_with_mock_session(mock_session)
    messages = [UserMessage(message="hi")]

    response, results = await agent.call(messages)  # type: ignore

    assert agent._session_client is None  # reset for next call
    assert agent._client is None
    assert isinstance(response, AssistantMessage)


@pytest.mark.asyncio
async def test_call_sends_only_new_messages_on_second_call():
    """Messages already sent in a previous call are not resent in the next call."""
    mock_run_1 = _make_acp_run("First response.")
    mock_run_2 = _make_acp_run("Second response.")
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(side_effect=[mock_run_1, mock_run_2])

    agent = _make_agent_with_mock_session(mock_session)
    messages = [UserMessage(message="first")]

    # First call
    await agent.call(messages)  # type: ignore
    first_call_input = mock_session.run_sync.call_args_list[0].args[0]
    assert "first" in first_call_input

    # Second call with a new message appended
    messages.append(UserMessage(message="second"))
    await agent.call(messages)  # type: ignore
    second_call_input = mock_session.run_sync.call_args_list[1].args[0]

    # Only the new message should be in the second input
    assert "second" in second_call_input
    assert "first" not in second_call_input


@pytest.mark.asyncio
async def test_call_includes_tool_preamble_in_input():
    mock_run = _make_acp_run("No tool needed.")
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(return_value=mock_run)

    def transition(state: str) -> str:
        """Transition workflow."""
        return state

    transition_tool = Tool.from_function(transition, return_to_workflow=True)

    agent = _make_agent_with_mock_session(mock_session)
    messages = [UserMessage(message="go")]
    await agent.call(messages, transition_tool)  # type: ignore

    call_input = mock_session.run_sync.call_args.args[0]
    assert "TOOL_CALL:" in call_input
    assert "transition" in call_input


@pytest.mark.asyncio
async def test_call_connection_error_returns_error_message():
    agent = AcpAgent(name="a", acp_agent_name="bot", url="http://localhost:19999")
    # Patch _ensure_connected to raise immediately
    with patch.object(agent, "_ensure_connected", side_effect=OSError("refused")):
        response, results = await agent.call([UserMessage(message="hi")])  # type: ignore

    assert results == []
    assert "Error connecting" in next((c.text for c in response.get_content(TextContent)), "")


@pytest.mark.asyncio
async def test_call_tool_execution_error_returns_error_result():
    mock_run = _make_acp_run('TOOL_CALL: boom({"x": 1})')
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(return_value=mock_run)

    def boom(x: int) -> str:
        raise ValueError("kaboom")

    boom_tool = Tool.from_function(boom, return_to_workflow=True)

    agent = _make_agent_with_mock_session(mock_session)
    response, results = await agent.call([UserMessage(message="go")], boom_tool)  # type: ignore

    assert len(results) == 1
    assert results[0].is_error is True
    assert "kaboom" in results[0].result


@pytest.mark.asyncio
async def test_call_non_workflow_tool_continues_loop():
    """A tool without return_to_workflow causes a second ACP call with the tool result."""
    mock_run_1 = _make_acp_run('TOOL_CALL: lookup({"key": "foo"})')
    mock_run_2 = _make_acp_run("The value is bar.")
    mock_session = MagicMock()
    mock_session.run_sync = AsyncMock(side_effect=[mock_run_1, mock_run_2])

    def lookup(key: str) -> str:
        return "bar"

    lookup_tool = Tool.from_function(lookup, return_to_workflow=False)

    agent = _make_agent_with_mock_session(mock_session)
    messages = [UserMessage(message="what is foo?")]

    response, results = await agent.call(messages, lookup_tool)  # type: ignore

    # Two ACP calls were made
    assert mock_session.run_sync.await_count == 2
    # Final response has no tool call
    assert results == []
    assert "bar" in next((c.text for c in response.get_content(TextContent)), "")
    # Tool result was included in the second ACP input
    second_input = mock_session.run_sync.call_args_list[1].args[0]
    assert "Tool result (lookup)" in second_input


def test_acp_agent_exported_from_package():
    from smagentic import AcpAgent as _AcpAgent  # noqa: PLC0415

    assert _AcpAgent is AcpAgent

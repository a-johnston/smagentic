import pytest
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from smagentic.agents.acp.tool_server import ToolCallCapture, ToolServer, _tool_to_mcp
from smagentic.tool import Tool, tool


def _make_echo_tool() -> Tool:
    @tool
    async def echo(message: str) -> str:
        """Echo a message back.

        Args:
            message: The message to echo.
        """
        return message

    return echo


def _make_failing_tool() -> Tool:
    @tool
    async def fail(reason: str) -> str:
        """Always fails.

        Args:
            reason: Why it failed.
        """
        raise ValueError(reason)

    return fail


def _make_exit_tool() -> Tool:
    @tool(return_to_workflow=True)
    async def transition(state: str) -> str:
        """Transition to a state.

        Args:
            state: Target state.
        """
        return state

    return transition


def test_tool_to_mcp_converts_name():
    t = _make_echo_tool()
    mcp_tool = _tool_to_mcp(t)
    assert mcp_tool.name == "echo"


def test_tool_to_mcp_converts_description():
    t = _make_echo_tool()
    mcp_tool = _tool_to_mcp(t)
    assert mcp_tool.description is not None
    assert "Echo a message" in mcp_tool.description


def test_tool_to_mcp_converts_schema():
    t = _make_echo_tool()
    mcp_tool = _tool_to_mcp(t)
    assert "message" in mcp_tool.inputSchema.get("properties", {})


def test_set_tools_updates_tool_map():
    server = ToolServer()
    echo = _make_echo_tool()
    server.set_tools([echo])
    assert "echo" in server._tools


def test_get_tool_calls_clears_exiting_results():
    server = ToolServer()
    echo = _make_echo_tool()
    capture = ToolCallCapture(tool=echo, arguments={}, result="old")
    server._exiting_results.append(capture)
    calls = server.get_exiting_tool_calls()
    assert server._exiting_results == []
    assert calls == [capture]


def test_url_raises_before_start():
    server = ToolServer()
    with pytest.raises(RuntimeError, match="not started"):
        _ = server.url


@pytest.fixture
async def running_server():
    server = ToolServer()
    await server.start()
    yield server
    await server.close()


async def test_start_assigns_port(running_server: ToolServer):
    assert running_server.port is not None
    assert running_server.port > 0


async def test_url_after_start(running_server: ToolServer):
    assert running_server.url.startswith("http://127.0.0.1:")
    assert running_server.url.endswith("/mcp")


async def test_close_clears_port():
    server = ToolServer()
    await server.start()
    assert server.port is not None
    await server.close()
    assert server.port is None


async def test_mcp_list_tools_via_http(running_server: ToolServer):
    echo = _make_echo_tool()
    running_server.set_tools([echo])

    async with (
        streamable_http_client(running_server.url) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.list_tools()
        names = [t.name for t in result.tools]
        assert "echo" in names


async def test_mcp_call_tool_via_http(running_server: ToolServer):
    echo = _make_echo_tool()
    running_server.set_tools([echo])

    async with (
        streamable_http_client(running_server.url) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool("echo", {"message": "hello"})
        assert not result.isError
        texts = [str(c.text) for c in result.content if hasattr(c, "text")]
        assert any("hello" in t for t in texts)


async def test_mcp_call_unknown_tool_returns_error(running_server: ToolServer):
    running_server.set_tools([])

    async with (
        streamable_http_client(running_server.url) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool("nonexistent", {})
        assert result.isError


async def test_exiting_tool_captures_result(running_server: ToolServer):
    exit_tool = _make_exit_tool()
    running_server.set_tools([exit_tool])

    async with (
        streamable_http_client(running_server.url) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool("transition", {"state": "done"})
        assert not result.isError

    assert len(running_server._exiting_results) == 1
    capture = running_server._exiting_results[0]
    assert capture.tool.name == "transition"
    assert capture.result == "done"
    assert capture.error is None


async def test_exiting_tool_error_not_captured(running_server: ToolServer):
    """An exiting tool that raises should NOT be recorded as an exit."""
    fail = _make_failing_tool()
    fail.return_to_workflow = True
    running_server.set_tools([fail])

    async with (
        streamable_http_client(running_server.url) as (read, write, _),
        ClientSession(read, write) as session,
    ):
        await session.initialize()
        result = await session.call_tool("fail", {"reason": "test error"})
        assert result.isError

    assert len(running_server._exiting_results) == 0

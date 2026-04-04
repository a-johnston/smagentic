from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from mcp.types import CallToolResult, TextContent
from mcp.types import Tool as McpTool

from smagentic.mcp import (
    HttpMcpTransport,
    McpToolbox,
    StdioMcpTransport,
    _extract_text,
)


def _make_mcp_tool(name: str = "echo", description: str = "Echo text") -> McpTool:
    return McpTool(
        name=name,
        description=description,
        inputSchema={
            "type": "object",
            "properties": {"text": {"type": "string", "description": "Text to echo"}},
            "required": ["text"],
        },
    )


def _make_call_result(text: str, is_error: bool = False) -> CallToolResult:
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        isError=is_error,
    )


def _mock_session(tools: list[McpTool] | None = None, call_result: CallToolResult | None = None):
    session = AsyncMock()
    list_result = MagicMock()
    list_result.tools = tools or []
    session.initialize = AsyncMock()
    session.list_tools = AsyncMock(return_value=list_result)
    session.call_tool = AsyncMock(return_value=call_result or _make_call_result("ok"))
    return session


@pytest.fixture
def toolbox():
    return McpToolbox(
        name="test-mcp",
        transport=StdioMcpTransport(command="echo", args=["hello"]),
    )


# --- Transport model tests ---


def test_stdio_transport_discriminator():
    t = StdioMcpTransport(command="node", args=["server.js"])
    assert t.model_dump()["type"] == "stdio"


def test_http_transport_discriminator():
    t = HttpMcpTransport(url="http://localhost:8080/mcp")
    assert t.model_dump()["type"] == "http"


def test_toolbox_serialization():
    tb = McpToolbox(
        name="test",
        transport=StdioMcpTransport(command="node", args=["server.js"]),
    )
    data = tb.model_dump()
    assert data["transport"]["type"] == "stdio"
    assert data["transport"]["command"] == "node"


# --- Connection lifecycle ---


async def test_connect_initializes_session(toolbox):
    session = _mock_session()
    with _patch_mcp_connect(session):
        await toolbox.connect()

    session.initialize.assert_awaited_once()
    assert toolbox._session is session


async def test_connect_is_idempotent(toolbox):
    session = _mock_session()
    with _patch_mcp_connect(session):
        await toolbox.connect()
        await toolbox.connect()

    session.initialize.assert_awaited_once()


async def test_close_cleans_up(toolbox):
    session = _mock_session()
    with _patch_mcp_connect(session):
        await toolbox.connect()
        await toolbox.close()

    assert toolbox._session is None
    assert toolbox._exit_stack is None


async def test_close_before_connect_is_safe(toolbox):
    await toolbox.close()  # must not raise


# --- get_tools ---


async def test_get_tools_returns_wrapped_tools(toolbox):
    mcp_tools = [_make_mcp_tool("echo", "Echo text"), _make_mcp_tool("add", "Add numbers")]
    session = _mock_session(tools=mcp_tools)
    with _patch_mcp_connect(session):
        tools = await toolbox.get_tools()

    assert len(tools) == 2
    assert tools[0].name == "echo"
    assert tools[1].name == "add"
    assert tools[0].description == "Echo text"


async def test_get_tools_preserves_input_schema(toolbox):
    mcp_tool = _make_mcp_tool()
    session = _mock_session(tools=[mcp_tool])
    with _patch_mcp_connect(session):
        tools = await toolbox.get_tools()

    assert tools[0].parameters == mcp_tool.inputSchema


async def test_get_tools_connects_lazily(toolbox):
    session = _mock_session(tools=[_make_mcp_tool()])
    with _patch_mcp_connect(session):
        assert toolbox._session is None
        await toolbox.get_tools()
        assert toolbox._session is not None


# --- Tool execution ---


async def test_wrapped_tool_calls_mcp_session(toolbox):
    session = _mock_session(
        tools=[_make_mcp_tool()],
        call_result=_make_call_result("hello back"),
    )
    with _patch_mcp_connect(session):
        tools = await toolbox.get_tools()
        result = await tools[0].get_callable()(text="hello")

    session.call_tool.assert_awaited_once_with("echo", {"text": "hello"})
    assert result == "hello back"


async def test_wrapped_tool_raises_on_mcp_error(toolbox):
    session = _mock_session(
        tools=[_make_mcp_tool()],
        call_result=_make_call_result("something broke", is_error=True),
    )
    with _patch_mcp_connect(session):
        tools = await toolbox.get_tools()
        with pytest.raises(RuntimeError, match="MCP tool 'echo' error"):
            await tools[0].get_callable()(text="hello")


async def test_wrapped_tool_empty_description(toolbox):
    mcp_tool = _make_mcp_tool()
    mcp_tool.description = None
    session = _mock_session(tools=[mcp_tool])
    with _patch_mcp_connect(session):
        tools = await toolbox.get_tools()
    assert tools[0].description == ""


# --- _extract_text ---


def test_extract_text_single_block():
    content = [TextContent(type="text", text="hello")]
    assert _extract_text(content) == "hello"


def test_extract_text_multiple_blocks():
    content = [
        TextContent(type="text", text="line 1"),
        TextContent(type="text", text="line 2"),
    ]
    assert _extract_text(content) == "line 1\nline 2"


def test_extract_text_skips_non_text():
    content = [TextContent(type="text", text="hello"), MagicMock(spec=[])]
    assert _extract_text(content) == "hello"


def test_extract_text_empty():
    assert _extract_text([]) == ""


# --- Helpers ---


def _patch_mcp_connect(session):
    """Patch the MCP transport and session creation to use the mock session."""
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def fake_stdio_client(*args, **kwargs):
        yield (MagicMock(), MagicMock())

    class FakeSessionCM:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return session

        async def __aexit__(self, *args):
            pass

    return patch.multiple(
        "smagentic.mcp",
        ClientSession=FakeSessionCM,
        stdio_client=fake_stdio_client,
    )

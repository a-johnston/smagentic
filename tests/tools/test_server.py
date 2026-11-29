from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager

import httpx
import httpx2
import mcp.types as types
import pytest
from mcp.client import Client
from mcp.client.streamable_http import streamable_http_client

from smagentic.tools import Tool, ToolServer

TOKEN = "s3cret-token"


def _echo(text: str) -> str:
    """Echo text back.

    Args:
        text: What to echo.
    """
    return f"echo: {text}"


def _fail(reason: str) -> str:
    raise ValueError(reason)


async def _finish(message: str) -> dict:
    return {"done": message}


@pytest.fixture
async def server() -> AsyncIterator[ToolServer]:
    srv = ToolServer(bind_host="127.0.0.1", token=TOKEN)
    await srv.start()
    srv.set_tools(
        [
            Tool.from_function(_echo, name="echo"),
            Tool.from_function(_fail, name="fail", exits=True),
            Tool.from_function(_finish, name="finish", exits=True),
        ]
    )
    try:
        yield srv
    finally:
        await srv.close()


@asynccontextmanager
async def mcp_client(url: str, token: str) -> AsyncGenerator[Client]:
    headers = {"Authorization": f"Bearer {token}"}
    async with (
        httpx2.AsyncClient(headers=headers) as http,
        Client(streamable_http_client(url, http_client=http)) as client,
    ):
        yield client


def text(result: types.CallToolResult) -> str:
    content = result.content[0]
    assert isinstance(content, types.TextContent)
    return content.text


async def test_lists_and_calls_tools(server: ToolServer):
    url = server.url("127.0.0.1")
    assert url == f"http://127.0.0.1:{server.port}/mcp"
    async with mcp_client(url, TOKEN) as client:
        tools = (await client.list_tools()).tools
        assert [t.name for t in tools] == ["echo", "fail", "finish"]
        assert tools[0].description == "Echo text back."
        assert tools[0].input_schema["required"] == ["text"]
        result = await client.call_tool("echo", {"text": "hi"})
        assert not result.is_error
        assert text(result) == "echo: hi"
    assert server.take_exits() == []


@pytest.mark.parametrize(
    "headers", [{}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}]
)
async def test_rejects_missing_or_wrong_token(server: ToolServer, headers):
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
    async with httpx.AsyncClient() as http:
        response = await http.post(server.url("127.0.0.1"), json=body, headers=headers)
    assert response.status_code == 401


async def test_handler_error_is_tool_error(server: ToolServer):
    async with mcp_client(server.url("127.0.0.1"), TOKEN) as client:
        result = await client.call_tool("fail", {"reason": "nope"})
    assert result.is_error
    assert text(result) == "nope"
    assert server.take_exits() == []


async def test_exiting_call_reported_once(server: ToolServer):
    async with mcp_client(server.url("127.0.0.1"), TOKEN) as client:
        result = await client.call_tool("finish", {"message": "bye"})
    assert not result.is_error
    exits = server.take_exits()
    assert [(e.name, e.arguments, e.result) for e in exits] == [
        ("finish", {"message": "bye"}, {"done": "bye"})
    ]
    assert server.take_exits() == []


async def test_unknown_tool_is_tool_error(server: ToolServer):
    async with mcp_client(server.url("127.0.0.1"), TOKEN) as client:
        result = await client.call_tool("missing", {})
    assert result.is_error
    assert "Unknown tool 'missing'" in text(result)

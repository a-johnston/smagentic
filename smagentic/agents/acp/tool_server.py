"""In-process MCP server that exposes smagentic tools to ACP agents.

The ToolServer is created per ACP session by the transport, which passes its URL
to new_session(mcp_servers=[...]). The AcpAgent updates the tool set via set_tools()
before each invocation. The MCP list_tools handler returns the current tool set,
and call_tool dispatches to the corresponding smagentic Tool handler.

Tools with return_to_workflow=True are captured out-of-band: the handler stores the
result in exiting_results so the caller can detect workflow-exiting tool calls after
the ACP prompt completes.
"""

import asyncio
import contextlib
import inspect
import logging
from dataclasses import dataclass
from typing import Any

import mcp.types as mcp_types
import uvicorn
from mcp.server.lowlevel.server import Server as McpServer
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Mount

from smagentic.tool import Tool

log = logging.getLogger(__name__)


def _tool_to_mcp(tool: Tool) -> mcp_types.Tool:
    return mcp_types.Tool(
        name=tool.name,
        description=tool.description,
        inputSchema=tool.parameters,
    )


@dataclass
class ToolCallCapture:
    """Captured result from a tool call, including the original Tool metadata."""

    tool: Tool
    arguments: dict[str, Any]
    result: Any
    error: Exception | None = None


class ToolServer:
    """An in-process MCP server exposing a dynamic set of smagentic Tools. One server runs for each
    ACP session and has its lifecycle managed by the relevant transport instance. Callers should check
    get_exiting_tool_calls after interacting with the agent.
    """

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}
        self._mcp_server = self._build_mcp_server()
        self._session_manager = StreamableHTTPSessionManager(
            app=self._mcp_server,
            json_response=True,
        )
        self._serve_task: asyncio.Task[None] | None = None
        self._started = asyncio.Event()
        self.port: int | None = None
        self._exiting_results: list[ToolCallCapture] = []

    @property
    def url(self) -> str:
        if self.port is None:
            raise RuntimeError("ToolServer not started")
        return f"http://127.0.0.1:{self.port}/mcp"

    def set_tools(self, tools: list[Tool]) -> None:
        """Replace the current tool set. Takes effect on next list_tools call."""
        if self._exiting_results:
            log.warning("exiting_results present: get_exiting_results not called")
            self._exiting_results.clear()
        new_tools = {t.name: t for t in tools}
        if self._tools != new_tools:
            self._tools = new_tools
            # TODO: Notify mcp client that tool list has changed

    def get_exiting_tool_calls(self) -> list[ToolCallCapture]:
        """Return any captured exiting tool calls. This resets the internal state of the ToolServer
        such that each captured tool call is only returned once."""
        ret = self._exiting_results
        self._exiting_results = []
        return ret

    def _build_mcp_server(self) -> McpServer:
        server = McpServer("smagentic-tools")

        @server.list_tools()
        async def list_tools() -> list[mcp_types.Tool]:
            return [_tool_to_mcp(t) for t in self._tools.values()]

        @server.call_tool()
        async def call_tool(name: str, arguments: dict[str, Any]) -> list[mcp_types.TextContent]:
            tool = self._tools.get(name)
            if tool is None:
                raise ValueError(f"Unknown tool: {name}")
            try:
                if inspect.iscoroutinefunction(tool.handler):
                    result = await tool.handler(**arguments)
                else:
                    result = await asyncio.to_thread(tool.get_callable(), **arguments)
            except Exception:
                raise
            if tool.return_to_workflow:
                self._exiting_results.append(
                    ToolCallCapture(tool=tool, arguments=arguments, result=result)
                )
            text = str(result) if result is not None else ""
            return [mcp_types.TextContent(type="text", text=text)]

        return server

    def _build_asgi_app(self) -> Starlette:
        return Starlette(
            routes=[
                Mount("/mcp", app=self._session_manager.handle_request),
            ],
        )

    async def start(self) -> None:
        app = self._build_asgi_app()

        config = uvicorn.Config(
            app=app,
            host="127.0.0.1",
            port=0,
            ws="websockets-sansio",
            log_level="warning",
        )
        server = uvicorn.Server(config)

        async def _serve() -> None:
            async with self._session_manager.run():
                original_startup = server.startup

                async def patched_startup(sockets=None) -> None:
                    await original_startup(sockets)
                    if server.servers:
                        for s in server.servers:
                            for sock in s.sockets:
                                self.port = sock.getsockname()[1]
                                break
                            break
                    self._started.set()

                server.startup = patched_startup  # type: ignore[assignment]
                await server.serve()

        self._serve_task = asyncio.create_task(_serve())
        await self._started.wait()
        log.info("ToolServer started on port %d", self.port)

    async def close(self) -> None:
        if self._serve_task is not None:
            self._serve_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._serve_task
            self._serve_task = None
            self.port = None
            log.info("ToolServer closed")

import asyncio
import contextlib
import inspect
import logging
from typing import TYPE_CHECKING, Any

from smagentic.messages import ToolCall, ToolResult
from smagentic.tool import Tool

if TYPE_CHECKING:
    import mcp
    from mcp import ServerSession
    from mcp.server.lowlevel.server import Server
    from starlette.applications import Starlette

log = logging.getLogger(__name__)


def _tool_to_mcp(tool: Tool) -> mcp.types.Tool:
    import mcp

    return mcp.types.Tool(
        name=tool.name,
        description=tool.description,
        inputSchema=tool.parameters,
    )


class ToolServer:
    """An in-process MCP server exposing a dynamic set of smagentic Tools. One server runs for each
    ACP session and has its lifecycle managed by the relevant transport instance. Callers should check
    get_exiting_tool_calls after interacting with the agent.
    """

    def __init__(self, host: str = "127.0.0.1") -> None:
        from mcp.server.streamable_http_manager import StreamableHTTPSessionManager

        self.host = host
        self._tools: dict[str, Tool] = {}
        self._mcp_server = self._build_mcp_server()
        self._session_manager = StreamableHTTPSessionManager(
            app=self._mcp_server,
            json_response=True,
        )
        self._serve_task: asyncio.Task[None] | None = None
        self._started = asyncio.Event()
        self.port: int | None = None
        self._exiting_results: list[ToolResult] = []
        self._server_session: ServerSession | None = None

    def try_cache_session(self) -> None:
        if not self._server_session:
            with contextlib.suppress(LookupError):
                self._server_session = self._mcp_server.request_context.session

    @property
    def url(self) -> str:
        if self.port is None:
            raise RuntimeError("ToolServer not started")
        return f"http://{self.host}:{self.port}/mcp"

    async def set_tools(self, tools: list[Tool]) -> None:
        """Replace the current tool set. Takes effect on next list_tools call.

        This is called outside of an MCP request context (before conn.prompt), so it
        cannot send a list_changed notification. Use update_tools() from inside a
        call_tool handler when the tool set changes mid-session.
        """
        if self._exiting_results:
            log.warning("exiting_results present: get_exiting_results not called")
            self._exiting_results.clear()
        new_tools = {t.name: t for t in tools}
        if self._tools != new_tools:
            self._tools = new_tools
            if self._server_session:
                await self._server_session.send_tool_list_changed()

    async def update_tools(self, tools: list[Tool]) -> None:
        """Replace tool set and notify the MCP client of the change.

        Must be called from within an MCP request handler (e.g. call_tool) so that
        the server's request context is available for sending notifications.
        """
        self._tools = {t.name: t for t in tools}
        try:
            session = self._mcp_server.request_context.session
            await session.send_tool_list_changed()
        except LookupError:
            log.debug("No MCP request context available for tool list changed notification")

    def get_exiting_tool_calls(self) -> list[ToolResult]:
        """Return any captured exiting tool calls. This resets the internal state of the ToolServer
        such that each captured tool call is only returned once."""
        ret = self._exiting_results
        self._exiting_results = []
        return ret

    def _build_mcp_server(self) -> Server:
        from mcp.server.lowlevel.server import NotificationOptions, Server

        server = Server("smagentic-tools")

        # Advertise tools.listChanged capability so clients know to watch for notifications.
        _orig_create_init = server.create_initialization_options

        def _create_init_with_tools_changed(notification_options=None, **kwargs):
            if not notification_options:
                notification_options = NotificationOptions(tools_changed=True)
            return _orig_create_init(notification_options=notification_options, **kwargs)

        server.create_initialization_options = _create_init_with_tools_changed  # ty:ignore[invalid-assignment]

        @server.list_tools()
        async def list_tools() -> list[mcp.types.Tool]:
            self.try_cache_session()
            return [_tool_to_mcp(t) for t in self._tools.values()]

        @server.call_tool()
        async def call_tool(name: str, arguments: dict[str, Any]) -> list[mcp.types.TextContent]:
            import mcp

            self.try_cache_session()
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
                tool_result = ToolResult(
                    tool_call=ToolCall(name=name, kwargs=arguments),
                    result=result,
                    is_error=False,
                    return_to_workflow=True,
                )
                self._exiting_results.append(tool_result)
            text = str(result) if result is not None else ""
            return [mcp.types.TextContent(type="text", text=text)]

        return server

    def _build_asgi_app(self) -> Starlette:
        from starlette.applications import Starlette
        from starlette.routing import Mount

        return Starlette(
            routes=[
                Mount("/mcp", app=self._session_manager.handle_request),
            ],
        )

    async def start(self) -> None:
        import uvicorn

        app = self._build_asgi_app()

        config = uvicorn.Config(
            app=app,
            host=self.host,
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

                server.startup = patched_startup  # ty:ignore[invalid-assignment]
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

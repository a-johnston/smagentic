import asyncio
import contextlib
import hmac
import inspect
import logging
import socket
from collections.abc import Generator
from typing import Any

import mcp.types as types
import uvicorn
from mcp.server.lowlevel.server import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.responses import PlainTextResponse
from starlette.types import Receive, Scope, Send

from smagentic.tools.tool import Tool, ToolResult

log = logging.getLogger(__name__)

_PATH = "/mcp"


class _EmbeddedServer(uvicorn.Server):
    """A uvicorn server that leaves signal handling to the process that embeds it."""

    @contextlib.contextmanager
    def capture_signals(self) -> Generator[None]:
        yield


class ToolServer:
    """A per-session MCP server (Streamable HTTP) serving smagentic's control tools.

    Bound to `bind_host` on an ephemeral port. Every request must carry
    `Authorization: Bearer <token>`; anything else gets HTTP 401.
    """

    def __init__(self, bind_host: str, token: str) -> None:
        self.bind_host = bind_host
        self._expected = f"Bearer {token}".encode()
        self._tools: dict[str, Tool] = {}
        self._exits: list[ToolResult] = []
        self._port: int | None = None
        self._server: _EmbeddedServer | None = None
        self._serve_task: asyncio.Task[None] | None = None
        self._manager: StreamableHTTPSessionManager | None = None

    @property
    def port(self) -> int:
        if self._port is None:
            raise RuntimeError("ToolServer not started")
        return self._port

    def url(self, advertise_host: str) -> str:
        """The URL agents use, given the address they reach the host on."""
        host = f"[{advertise_host}]" if ":" in advertise_host else advertise_host
        return f"http://{host}:{self.port}{_PATH}"

    def set_tools(self, tools: list[Tool]) -> None:
        self._tools = {t.name: t for t in tools}

    def take_exits(self) -> list[ToolResult]:
        """Successful calls of `exits=True` tools since the last call; each is returned once."""
        exits, self._exits = self._exits, []
        return exits

    async def _list_tools(self, _ctx: Any, _params: Any) -> types.ListToolsResult:
        return types.ListToolsResult(
            tools=[
                types.Tool(name=t.name, description=t.description, input_schema=t.parameters)
                for t in self._tools.values()
            ]
        )

    async def _call_tool(
        self, _ctx: Any, params: types.CallToolRequestParams
    ) -> types.CallToolResult:
        arguments = params.arguments or {}
        try:
            tool = self._tools.get(params.name)
            if tool is None:
                raise ValueError(f"Unknown tool {params.name!r}; available: {sorted(self._tools)}")
            result = tool.handler(**arguments)
            if inspect.isawaitable(result):
                result = await result
        except Exception as exc:
            log.info("Tool %s failed: %s", params.name, exc)
            return types.CallToolResult(
                content=[types.TextContent(type="text", text=str(exc) or type(exc).__name__)],
                is_error=True,
            )
        if tool.exits:
            self._exits.append(ToolResult(name=tool.name, arguments=arguments, result=result))
        text = result if isinstance(result, str) else ("" if result is None else str(result))
        return types.CallToolResult(content=[types.TextContent(type="text", text=text)])

    async def _app(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return
        authorization = dict(scope.get("headers", [])).get(b"authorization", b"")
        if not hmac.compare_digest(authorization, self._expected):
            await PlainTextResponse("unauthorized", status_code=401)(scope, receive, send)
            return
        if scope["path"].rstrip("/") != _PATH or self._manager is None:
            await PlainTextResponse("not found", status_code=404)(scope, receive, send)
            return
        await self._manager.handle_request(scope, receive, send)

    async def start(self) -> None:
        if self._serve_task is not None:
            return
        mcp_server = Server(
            "smagentic",
            on_list_tools=self._list_tools,
            on_call_tool=self._call_tool,
        )
        self._manager = StreamableHTTPSessionManager(
            app=mcp_server, json_response=True, session_idle_timeout=None
        )
        family = socket.AF_INET6 if ":" in self.bind_host else socket.AF_INET
        sock = socket.socket(family, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.bind_host, 0))
        sock.listen()
        sock.setblocking(False)
        self._port = sock.getsockname()[1]
        config = uvicorn.Config(
            app=self._app,
            interface="asgi3",
            lifespan="off",
            log_level="warning",
            timeout_graceful_shutdown=1,
        )
        self._server = _EmbeddedServer(config)
        manager, server = self._manager, self._server

        async def serve() -> None:
            async with manager.run():
                await server.serve(sockets=[sock])

        self._serve_task = asyncio.create_task(serve())
        while not server.started:
            if self._serve_task.done():
                await self._serve_task  # raises the startup error
                raise RuntimeError("ToolServer exited during startup")
            await asyncio.sleep(0.01)
        log.debug("ToolServer on %s:%d", self.bind_host, self._port)

    async def close(self) -> None:
        task, self._serve_task = self._serve_task, None
        if task is None:
            return
        if self._server is not None:
            self._server.should_exit = True
        try:
            await asyncio.wait_for(asyncio.shield(task), timeout=5)
        except TimeoutError:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._port = None
        self._manager = None
        self._server = None

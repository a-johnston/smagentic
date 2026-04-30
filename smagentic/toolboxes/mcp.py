import logging
from contextlib import AsyncExitStack, asynccontextmanager
from typing import TYPE_CHECKING, Any

from pydantic import Field

from smagentic._optional import require
from smagentic.magic import MagicModel
from smagentic.tool import Tool
from smagentic.toolboxes.toolbox import Toolbox

if TYPE_CHECKING:
    from mcp.client.session import ClientSession


log = logging.getLogger(__name__)


class McpTransport(MagicModel, abstract=True):
    """Transport configuration for connecting to an MCP server."""


class StdioMcpTransport(McpTransport):
    command: str
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] | None = None


class HttpMcpTransport(McpTransport):
    url: str
    headers: dict[str, str] | None = None


class McpToolbox(Toolbox):
    """A toolbox that connects to an external MCP server and wraps its tools."""

    transport: McpTransport

    _exit_stack: AsyncExitStack | None = None
    _any_session: Any = None

    @property
    def _session(self) -> ClientSession | None:
        return self._any_session

    async def connect(self) -> None:
        require("mcp", "mcp")
        from mcp.client.session import ClientSession

        if self._session is not None:
            return

        stack = AsyncExitStack()
        self._exit_stack = stack

        read_stream, write_stream = await stack.enter_async_context(self._open_transport())
        session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
        await session.initialize()
        self._any_session = session
        log.info("MCP toolbox '%s' connected", self.name)

    async def close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
            self._exit_stack = None
            self._any_session = None
            log.info("MCP toolbox '%s' closed", self.name)

    async def get_tools(self) -> list[Tool]:
        await self.connect()
        assert self._session
        result = await self._session.list_tools()
        return [self._wrap_tool(t) for t in result.tools]

    def _wrap_tool(self, mcp_tool: Any) -> Tool:
        assert self._session
        session = self._session
        tool_name = mcp_tool.name

        async def handler(**kwargs: Any) -> str:

            result = await session.call_tool(tool_name, kwargs)
            if result.isError:
                msg = f"MCP tool '{tool_name}' error: " + _extract_text(result.content)
                raise RuntimeError(msg)
            return _extract_text(result.content)

        return Tool(
            name=mcp_tool.name,
            description=mcp_tool.description or "",
            parameters=mcp_tool.inputSchema,
            handler=handler,
        )

    def _open_transport(self) -> Any:
        from mcp.client.stdio import StdioServerParameters, stdio_client

        match self.transport:
            case StdioMcpTransport():
                return stdio_client(
                    StdioServerParameters(
                        command=self.transport.command,
                        args=self.transport.args,
                        env=self.transport.env,
                    )
                )
            case HttpMcpTransport():
                return _streamable_http_adapter(
                    self.transport.url,
                    self.transport.headers,
                )
            case _:
                raise ValueError(f"Unsupported MCP transport: {self.transport}")


def _extract_text(content: list[Any]) -> str:
    from mcp.types import TextContent

    parts = [block.text for block in content if isinstance(block, TextContent)]
    return "\n".join(parts)


@asynccontextmanager
async def _streamable_http_adapter(url: str, headers: dict[str, str] | None):
    from mcp.client.streamable_http import streamablehttp_client

    """Adapt streamablehttp_client (yields 3-tuple) to yield (read, write)."""
    async with streamablehttp_client(url, headers=headers) as (read, write, _get_sid):
        yield read, write

import logging
import os
from abc import abstractmethod
from typing import TYPE_CHECKING, Any

from pydantic import PrivateAttr
from pydantic_magic import MagicModel

from smagentic.agents.acp.tool_server import ToolServer
from smagentic.agents.session import Session

if TYPE_CHECKING:
    from acp.client import ClientSideConnection

    from smagentic.agents.acp.client import AcpClient

log = logging.getLogger(__name__)


class AcpTransport(MagicModel, abstract=True):
    @abstractmethod
    async def create_session(self) -> Session:
        raise NotImplementedError

    @abstractmethod
    async def cleanup_session(self, session: Session) -> None:
        raise NotImplementedError

    @abstractmethod
    async def run(self, input: str, session: Session) -> str:
        raise NotImplementedError

    @abstractmethod
    async def get_tool_server(self, session: Session) -> ToolServer:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class StdioAcpTransport(AcpTransport):
    command: list[str]
    # Session working directory as seen by the agent process; defaults to the host cwd.
    cwd: str | None = None
    # Address the per-session MCP tool server binds to and advertises. An agent running in a
    # container needs a guest-reachable address, e.g. the container bridge's host gateway.
    tool_host: str = "127.0.0.1"

    _any_client: Any = PrivateAttr(default=None)
    _conn: Any = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)
    _tool_servers: dict[str, ToolServer] = PrivateAttr(default_factory=dict)
    _sessions: dict[str, Session] = PrivateAttr(default_factory=dict)

    @property
    def _client(self) -> AcpClient:
        from smagentic.agents.acp.client import AcpClient

        if not self._any_client:
            self._any_client = AcpClient()
        return self._any_client

    async def _ensure_connected(self) -> ClientSideConnection:
        from acp import spawn_agent_process

        if self._conn is None:
            cmd, *args = self.command
            cm = spawn_agent_process(self._client, cmd, *args)
            conn, _ = await cm.__aenter__()
            self._cm = cm
            self._conn = conn
            await conn.initialize(protocol_version=1)
        return self._conn

    async def _ensure_session(self, session: Session) -> str:
        if not session.session_id:
            new_session = await self.create_session()
            if not new_session.session_id:
                raise RuntimeError("Failed to create new session_id")
            session.session_id = new_session.session_id
        elif session.session_id not in self._tool_servers:
            raise ValueError("Invalid session")

        self._sessions[session.session_id] = session
        return session.session_id

    async def get_tool_server(self, session: Session) -> ToolServer:
        return self._tool_servers[await self._ensure_session(session)]

    async def run(self, input: str, session: Session) -> str:
        from acp import text_block

        conn = await self._ensure_connected()
        session_id = await self._ensure_session(session)

        self._client.reset(session_id)
        await conn.prompt(session_id=session_id, prompt=[text_block(input)])
        return self._client.collected_response(session_id)

    async def create_session(self) -> Session:
        from acp.schema import HttpMcpServer

        conn = await self._ensure_connected()
        tool_server = ToolServer(host=self.tool_host)
        await tool_server.start()

        http_server = HttpMcpServer(
            type="http",
            name="smagentic-tools",
            url=tool_server.url,
            headers=[],
        )

        response = await conn.new_session(cwd=self.cwd or os.getcwd(), mcp_servers=[http_server])
        session = Session(session_id=response.session_id)
        self._tool_servers[response.session_id] = tool_server
        return session

    async def cleanup_session(self, session: Session) -> None:
        if not (session_id := session.session_id):
            return
        self._sessions.pop(session_id, None)
        if tool_server := self._tool_servers.pop(session_id, None):
            await tool_server.close()
            conn = await self._ensure_connected()
            await conn.close_session(session_id=session_id)

    async def close(self) -> None:
        for session in list(self._sessions.values()):
            await self.cleanup_session(session)
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None
        for server in self._tool_servers.values():
            await server.close()
        self._tool_servers.clear()

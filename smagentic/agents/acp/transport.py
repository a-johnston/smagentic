import asyncio
import contextlib
import logging
import os
from abc import abstractmethod
from typing import Any

from acp import spawn_agent_process, text_block
from acp.client import ClientSideConnection
from acp.schema import (
    HttpMcpServer,
    PromptResponse,
)
from pydantic import PrivateAttr

from smagentic.agents.acp.client import AcpClient
from smagentic.agents.acp.tool_server import ToolServer
from smagentic.agents.session import Session
from smagentic.magic import MagicModel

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

    _client: AcpClient = PrivateAttr(default_factory=AcpClient)
    _conn: ClientSideConnection | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)
    _tool_servers: dict[str, ToolServer] = PrivateAttr(default_factory=dict)
    _sessions: dict[str, Session] = PrivateAttr(default_factory=dict)
    _prompt_tasks: dict[str, asyncio.Task[PromptResponse]] = PrivateAttr(default_factory=dict)

    async def _ensure_connected(self) -> ClientSideConnection:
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
        conn = await self._ensure_connected()
        session_id = await self._ensure_session(session)

        self._client.reset(session_id)
        await conn.prompt(session_id=session_id, prompt=[text_block(input)])
        return self._client.collected_response(session_id)

    async def create_session(self) -> Session:
        conn = await self._ensure_connected()
        tool_server = ToolServer()
        await tool_server.start()

        http_server = HttpMcpServer(
            type="http",
            name="smagentic-tools",
            url=tool_server.url,
            headers=[],
        )

        response = await conn.new_session(cwd=os.getcwd(), mcp_servers=[http_server])
        session = Session(session_id=response.session_id)
        self._tool_servers[response.session_id] = tool_server
        return session

    async def cleanup_session(self, session: Session) -> None:
        if not (session_id := session.session_id):
            return
        self._sessions.pop(session_id, None)
        if prompt_task := self._prompt_tasks.pop(session_id, None):
            prompt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await prompt_task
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

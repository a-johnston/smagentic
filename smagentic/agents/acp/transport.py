import asyncio
import contextlib
import logging
import os
from abc import abstractmethod
from collections.abc import Callable, Coroutine
from typing import Any

from acp import (
    CreateTerminalResponse,
    PromptResponse,
    ReadTextFileResponse,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
    spawn_agent_process,
    text_block,
)
from acp.client import ClientSideConnection
from acp.interfaces import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AvailableCommandsUpdate,
    Client,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    PermissionOption,
    SessionInfoUpdate,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UsageUpdate,
    UserMessageChunk,
)
from acp.schema import (
    AllowedOutcome,
    DeniedOutcome,
    EnvVariable,
    HttpMcpServer,
    RequestPermissionResponse,
)
from pydantic import PrivateAttr

from smagentic.agents.acp.tool_server import ToolServer
from smagentic.agents.acp.unified_tool_call import UnifiedToolCall
from smagentic.agents.session import Session
from smagentic.magic import MagicModel
from smagentic.messages import PermissionPrompt
from smagentic.permissions import permission_from_tool_call
from smagentic.tool import Tool, ToolKind

log = logging.getLogger(__name__)

_PermissionHandler = Callable[
    [list[PermissionOption], str, ToolCallUpdate],
    Coroutine[Any, Any, RequestPermissionResponse],
]


def _map_tool_kind(acp_kind: str | None) -> ToolKind:
    if acp_kind is None:
        return ToolKind.Other
    try:
        return ToolKind(str(acp_kind))
    except ValueError:
        return ToolKind.Other


class AcpClient(Client):
    def __init__(self, permission_handler: _PermissionHandler | None = None) -> None:
        self._parts: dict[str, list[str]] = {}
        self._active_tool_calls: dict[str, UnifiedToolCall] = {}
        self._permission_handler = permission_handler

    def reset(self, session_id: str) -> None:
        self._parts[session_id] = []

    def collected_response(self, session_id: str) -> str:
        return "\n".join(self._parts.pop(session_id, []))

    async def session_update(
        self,
        session_id: str,
        update: UserMessageChunk
        | AgentMessageChunk
        | AgentThoughtChunk
        | ToolCallStart
        | ToolCallProgress
        | AgentPlanUpdate
        | AvailableCommandsUpdate
        | CurrentModeUpdate
        | ConfigOptionUpdate
        | SessionInfoUpdate
        | UsageUpdate,
        **kwargs: Any,
    ) -> None:
        if isinstance(update, AgentMessageChunk):
            block = update.content
            if hasattr(block, "text"):
                self._parts.setdefault(session_id, []).append(block.text)
        elif isinstance(update, ToolCallStart):
            self._active_tool_calls[update.tool_call_id] = UnifiedToolCall(start=update)
        elif isinstance(update, ToolCallUpdate):
            if update.status in {"completed", "failed"}:
                self._active_tool_calls.pop(update.tool_call_id, None)
            elif update.tool_call_id in self._active_tool_calls:
                self._active_tool_calls[update.tool_call_id].update(update)

    async def request_permission(
        self,
        options: list[PermissionOption],
        session_id: str,
        tool_call: ToolCallUpdate,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        if self._permission_handler is None:
            raise NotImplementedError("No permission handler configured")
        return await self._permission_handler(options, session_id, tool_call)

    async def write_text_file(
        self, content: str, path: str, session_id: str, **kwargs: Any
    ) -> None:
        raise NotImplementedError("ACP file write is not supported")

    async def read_text_file(
        self,
        path: str,
        session_id: str,
        limit: int | None = None,
        line: int | None = None,
        **kwargs: Any,
    ) -> ReadTextFileResponse:
        raise NotImplementedError

    async def create_terminal(
        self,
        command: str,
        session_id: str,
        args: list[str] | None = None,
        cwd: str | None = None,
        env: list[EnvVariable] | None = None,
        output_byte_limit: int | None = None,
        **kwargs: Any,
    ) -> CreateTerminalResponse:
        raise NotImplementedError

    async def terminal_output(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> TerminalOutputResponse:
        raise NotImplementedError

    async def release_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> None:
        pass

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> WaitForTerminalExitResponse:
        raise NotImplementedError

    async def kill_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> None:
        pass

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        pass

    def on_connect(self, conn: Any) -> None:
        pass


class AcpTransport(MagicModel, abstract=True):
    @abstractmethod
    async def create_session(self) -> Session:
        raise NotImplementedError

    @abstractmethod
    async def cleanup_session(self, session: Session) -> None:
        raise NotImplementedError

    @abstractmethod
    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        raise NotImplementedError

    @abstractmethod
    async def get_tool_server(self, session: Session) -> ToolServer:
        """Return the managed tool server for the given session."""
        raise NotImplementedError

    @abstractmethod
    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        """Resolve a pending permission request."""
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class StdioAcpTransport(AcpTransport):
    command: list[str]

    _client: AcpClient = PrivateAttr(default=None)  # type: ignore[assignment]
    _conn: ClientSideConnection | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)
    _tool_servers: dict[str, ToolServer] = PrivateAttr(default_factory=dict)
    _pending_tools: list[Tool] = PrivateAttr(default_factory=list)
    _last_session_id: str | None = PrivateAttr(default=None)
    _sessions: dict[str, Session] = PrivateAttr(default_factory=dict)
    _prompt_tasks: dict[str, asyncio.Task[PromptResponse]] = PrivateAttr(default_factory=dict)
    _pending_permissions: dict[str, asyncio.Future[bool]] = PrivateAttr(default_factory=dict)
    _permission_queues: dict[str, asyncio.Queue[PermissionPrompt]] = PrivateAttr(
        default_factory=dict
    )

    def model_post_init(self, __context: Any) -> None:
        self._client = AcpClient(permission_handler=self._handle_permission)

    async def _handle_permission(
        self, options: list[PermissionOption], session_id: str, tool_call: ToolCallUpdate
    ) -> RequestPermissionResponse:
        unified = self._client._active_tool_calls.get(tool_call.tool_call_id)
        acp_kind = unified.kind if unified else getattr(tool_call, "kind", None)
        kind = _map_tool_kind(acp_kind)
        title = (unified.title if unified else None) or getattr(tool_call, "title", None) or "Tool"

        locations = unified.locations if unified else None
        path = locations[0].path if locations else None
        command = title if kind == ToolKind.Execute else None

        requested = permission_from_tool_call(kind=kind, path=path, command=command)

        session = self._sessions.get(session_id)
        if session is not None:
            policy = session.permissions.test(requested)
            if policy is True:
                allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
                return RequestPermissionResponse(
                    outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
                )
            elif policy is False:
                return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

        prompt = PermissionPrompt(
            tool_call_id=tool_call.tool_call_id,
            title=title,
            permission=requested,
        )

        future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
        self._pending_permissions[tool_call.tool_call_id] = future
        queue = self._permission_queues.get(session_id)
        if queue is None:
            queue = asyncio.Queue()
            self._permission_queues[session_id] = queue
        await queue.put(prompt)
        allowed = await future

        if allowed:
            allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
            )
        else:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        future = self._pending_permissions.pop(tool_call_id, None)
        if future is not None:
            future.set_result(allowed)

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

        if session.session_id not in self._permission_queues:
            self._permission_queues[session.session_id] = asyncio.Queue()
        self._sessions[session.session_id] = session
        return session.session_id

    async def get_tool_server(self, session: Session) -> ToolServer:
        return self._tool_servers[await self._ensure_session(session)]

    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        conn = await self._ensure_connected()
        session_id = await self._ensure_session(session)

        if session_id not in self._prompt_tasks:
            self._client.reset(session_id)
            prompt_task = conn.prompt(session_id=session_id, prompt=[text_block(input)])
            self._prompt_tasks[session_id] = asyncio.create_task(prompt_task)

        prompt_task = self._prompt_tasks[session_id]
        # TODO: Redesign this to handle multiple permission requests by handling them seperately
        # from tasks and queueing them directly from the permission request handler.
        queue_waiter = asyncio.create_task(self._permission_queues[session_id].get())
        done, _ = await asyncio.wait(
            {prompt_task, queue_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )

        if queue_waiter in done:
            return queue_waiter.result()

        prompt_task.result()
        self._prompt_tasks.pop(session_id)
        queue_waiter.cancel()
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
        if permission_queue := self._permission_queues.pop(session_id, None):
            permission_queue.shutdown()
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
        self._permission_queues.clear()
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None
        for server in self._tool_servers.values():
            await server.close()
        self._tool_servers.clear()

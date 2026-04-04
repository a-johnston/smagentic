import asyncio
import contextlib
import os
from abc import abstractmethod
from collections.abc import Callable, Coroutine
from typing import Any

from acp import (
    CreateTerminalResponse,
    ReadTextFileResponse,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
    spawn_agent_process,
    text_block,
)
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
    RequestPermissionResponse,
)
from pydantic import PrivateAttr

from smagentic.agents.acp.unified_tool_call import UnifiedToolCall
from smagentic.agents.permissions import permission_from_tool_call
from smagentic.agents.session import Session
from smagentic.magic import MagicModel
from smagentic.messages import PermissionPrompt
from smagentic.tool import ToolKind

log = __import__("logging").getLogger(__name__)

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

    def collected(self, session_id: str) -> str:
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
    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        raise NotImplementedError

    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        pass

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class StdioAcpTransport(AcpTransport):
    command: list[str]

    _client: AcpClient = PrivateAttr(default=None)  # type: ignore[assignment]
    _conn: Any | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)
    _sessions: dict[str, Session] = PrivateAttr(default_factory=dict)
    _prompt_tasks: dict[str, asyncio.Task[None]] = PrivateAttr(default_factory=dict)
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
        if future is not None and not future.done():
            future.set_result(allowed)

    async def _ensure_connected(self) -> None:
        if self._conn is not None:
            return
        cmd, *args = self.command
        cm = spawn_agent_process(self._client, cmd, *args)
        conn, _ = await cm.__aenter__()
        self._cm = cm
        self._conn = conn
        await conn.initialize(protocol_version=1)

    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        await self._ensure_connected()
        assert self._conn is not None

        if session.session_id is None:
            new_session = await self._conn.new_session(cwd=os.getcwd(), mcp_servers=[])
            session.session_id = new_session.session_id

        sid = session.session_id
        assert sid is not None
        self._sessions[sid] = session

        if sid not in self._prompt_tasks:
            self._client.reset(sid)
            self._prompt_tasks[sid] = asyncio.create_task(
                self._conn.prompt(
                    session_id=sid,
                    prompt=[text_block(input)],
                )
            )

        if sid not in self._permission_queues:
            self._permission_queues[sid] = asyncio.Queue()

        prompt_task = self._prompt_tasks[sid]
        queue_waiter = asyncio.create_task(self._permission_queues[sid].get())
        done, _ = await asyncio.wait(
            {prompt_task, queue_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )

        if prompt_task in done:
            prompt_task.result()
            del self._prompt_tasks[sid]
            del self._sessions[sid]
            self._permission_queues.pop(sid, None)
            queue_waiter.cancel()
            return self._client.collected(sid)

        # Permission prompt surfaced from queue
        return queue_waiter.result()

    async def close(self) -> None:
        for task in self._prompt_tasks.values():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._prompt_tasks.clear()
        self._sessions.clear()
        self._permission_queues.clear()
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None

import asyncio
import contextlib
import os
from abc import abstractmethod
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import Any, Literal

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
from smagentic.agents.permissions import PermissionRequest
from smagentic.agents.session import Session
from smagentic.magic import MagicModel
from smagentic.tool import ToolKind

log = __import__("logging").getLogger(__name__)

_PermissionHandler = Callable[
    [list[PermissionOption], ToolCallUpdate],
    Coroutine[Any, Any, RequestPermissionResponse],
]


def _map_tool_kind(acp_kind: str | None) -> ToolKind:
    if acp_kind is None:
        return ToolKind.Other
    try:
        return ToolKind(str(acp_kind))
    except ValueError:
        return ToolKind.Other


@dataclass
class PermissionPrompt:
    permission_id: str
    title: str
    kind: ToolKind
    options: list[PermissionOption]
    tool_call: ToolCallUpdate
    _resolve: Callable[[str | None], None] | None = dataclass_field(default=None, repr=False)

    def resolve(self, option_id: str | None = None) -> None:
        if self._resolve is None:
            raise RuntimeError("PermissionPrompt has no resolve handler")
        self._resolve(option_id)


class AcpClient(Client):
    def __init__(self, permission_handler: _PermissionHandler | None = None) -> None:
        self._parts: list[str] = []
        self._active_tool_calls: dict[str, UnifiedToolCall] = {}
        self._permission_handler = permission_handler

    def reset(self) -> None:
        self._parts.clear()

    def collected(self) -> str:
        return "\n".join(self._parts)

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
                self._parts.append(block.text)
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
        return await self._permission_handler(options, tool_call)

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

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class StdioAcpTransport(AcpTransport):
    command: list[str]
    permission_mode: Literal["allow", "deny", "prompt"] = "allow"

    _client: AcpClient = PrivateAttr(default=None)  # type: ignore[assignment]
    _conn: Any | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)
    _prompt_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _pending_permission: asyncio.Future[RequestPermissionResponse] | None = PrivateAttr(
        default=None
    )
    _pending_permission_request: PermissionPrompt | None = PrivateAttr(default=None)
    _permission_event: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _current_session: Session | None = PrivateAttr(default=None)
    _resume_session: Session | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._client = AcpClient(permission_handler=self._handle_permission)

    async def _handle_permission(
        self, options: list[PermissionOption], tool_call: ToolCallUpdate
    ) -> RequestPermissionResponse:
        unified = self._client._active_tool_calls.get(tool_call.tool_call_id)
        acp_kind = unified.kind if unified else getattr(tool_call, "kind", None)
        kind = _map_tool_kind(acp_kind)
        title = (unified.title if unified else None) or getattr(tool_call, "title", None) or "Tool"

        if self._current_session is not None:
            policy = self._current_session.permissions.test(PermissionRequest(tool_kind=kind))
            if policy is True:
                allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
                return RequestPermissionResponse(
                    outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
                )
            elif policy is False:
                return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

        if self.permission_mode == "deny":
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        if self.permission_mode == "allow":
            allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
            )

        permission_id = f"perm-{tool_call.tool_call_id}"
        self._pending_permission_request = PermissionPrompt(
            permission_id=permission_id,
            title=title,
            kind=kind,
            options=options,
            tool_call=tool_call,
        )
        self._pending_permission = asyncio.get_running_loop().create_future()
        self._permission_event.set()
        return await self._pending_permission

    def _make_option_resolver(self) -> Callable[[str | None], None]:
        def _resolve(option_id: str | None) -> None:
            if option_id is None:
                resp = RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
            else:
                resp = RequestPermissionResponse(
                    outcome=AllowedOutcome(outcome="selected", option_id=option_id)
                )
            self.resolve_permission(resp)

        return _resolve

    def resolve_permission(self, response: RequestPermissionResponse) -> None:
        future = self._pending_permission
        if future is not None and not future.done():
            future.set_result(response)
        self._pending_permission = None
        self._pending_permission_request = None
        self._permission_event.clear()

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
        self._current_session = session

        if session.session_id is None:
            new_session = await self._conn.new_session(cwd=os.getcwd(), mcp_servers=[])
            session.session_id = new_session.session_id

        if self.permission_mode == "prompt":
            return await self._run_with_permissions(input, session)

        self._client.reset()
        await self._conn.prompt(
            session_id=session.session_id,
            prompt=[text_block(input)],
        )
        return self._client.collected()

    async def _run_with_permissions(self, input: str, session: Session) -> str | PermissionPrompt:
        assert self._conn is not None
        if self._prompt_task is None:
            self._client.reset()
            self._permission_event.clear()
            self._prompt_task = asyncio.create_task(
                self._conn.prompt(
                    session_id=session.session_id,
                    prompt=[text_block(input)],
                )
            )

        event_waiter = asyncio.create_task(self._permission_event.wait())
        done, _ = await asyncio.wait(
            {self._prompt_task, event_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )

        if self._prompt_task in done:
            self._prompt_task.result()
            self._prompt_task = None
            event_waiter.cancel()
            return self._client.collected()

        event_waiter.cancel()
        prompt = self._pending_permission_request
        assert prompt is not None
        prompt._resolve = self._make_option_resolver()
        self._resume_session = session
        return prompt

    async def close(self) -> None:
        if self._prompt_task is not None:
            self._prompt_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._prompt_task
            self._prompt_task = None
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None

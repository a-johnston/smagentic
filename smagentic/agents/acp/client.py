import logging
from collections.abc import Callable, Coroutine
from typing import Any

from acp import (
    CreateTerminalResponse,
    ReadTextFileResponse,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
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
from acp.schema import AllowedOutcome, DeniedOutcome, EnvVariable, RequestPermissionResponse

from smagentic.agents.acp.unified_tool_call import UnifiedToolCall
from smagentic.permissions import (
    PathRule,
    Permission,
    PermissionRequest,
    ToolKind,
    ToolKindRule,
)

log = logging.getLogger(__name__)

type PermissionHandler = Callable[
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


def permission_from_tool_call(tool_call: UnifiedToolCall) -> Permission:
    permission = Permission()
    permission.rules.append(ToolKindRule(kind=_map_tool_kind(tool_call.kind)))
    for location in tool_call.locations or []:
        permission.rules.append(PathRule(path=location.path))
    # TODO: Implement terminal support to flesh out command/execute permissions.
    return permission


class AcpClient(Client):
    def __init__(self) -> None:
        self._parts: dict[str, list[str]] = {}
        self._active_tool_calls: dict[str, UnifiedToolCall] = {}

    def reset(self, session_id: str) -> None:
        self._parts[session_id] = []

    def collected_response(self, session_id: str) -> str:
        return "\n".join(self._parts.pop(session_id, []))

    def _process_tool_update(self, update: ToolCallStart | ToolCallUpdate) -> UnifiedToolCall:
        if isinstance(update, ToolCallStart):
            tool_call = UnifiedToolCall(start=update)
            self._active_tool_calls[update.tool_call_id] = tool_call
        else:
            if update.tool_call_id not in self._active_tool_calls:
                start = ToolCallStart(
                    tool_call_id=update.tool_call_id,
                    title="<unknown>",
                    session_update="tool_call",
                )
                tool_call = self._process_tool_update(start)
            else:
                tool_call = self._active_tool_calls[update.tool_call_id]
            tool_call.update(update)
            if update.status in {"completed", "failed"}:
                self._active_tool_calls.pop(update.tool_call_id, None)

        return self._active_tool_calls[update.tool_call_id]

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
        elif isinstance(update, (ToolCallStart, ToolCallUpdate)):
            self._process_tool_update(update)

    async def request_permission(
        self,
        options: list[PermissionOption],
        session_id: str,
        tool_call: ToolCallUpdate,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        unified = self._process_tool_update(tool_call)
        permission = permission_from_tool_call(unified)
        allowed = await PermissionRequest(title=unified.title, permission=permission).request()

        # Always tell the ACP host "once" since smagentic manages persistence internally.
        if allowed:
            allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
            )
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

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

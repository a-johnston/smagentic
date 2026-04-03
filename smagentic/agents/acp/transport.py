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
    DeniedOutcome,
    EnvVariable,
    RequestPermissionResponse,
)
from pydantic import PrivateAttr

from smagentic.agents.acp.unified_tool_call import UnifiedToolCall
from smagentic.agents.session import Session
from smagentic.magic import MagicModel

log = __import__("logging").getLogger(__name__)

_PermissionHandler = Callable[
    [list[PermissionOption], ToolCallUpdate],
    Coroutine[Any, Any, RequestPermissionResponse],
]


class AcpClient(Client):
    """Collects streamed agent response text from ``session_update``. Permission
    requests are delegated to the injected ``permission_handler``; if none is
    provided ``request_permission`` raises ``NotImplementedError``. All other
    protocol methods are silent no-ops where the return value is ``None``.
    """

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
        # AgentMessageChunk (and other ContentChunk subclasses) have a single
        # 'content' block. Collect text from agent message chunks only.
        if isinstance(update, AgentMessageChunk):
            block = update.content
            if hasattr(block, "text"):
                self._parts.append(block.text)
        elif isinstance(update, ToolCallStart):
            self._active_tool_calls[update.tool_call_id] = UnifiedToolCall(start=update)
        elif isinstance(update, ToolCallUpdate):
            if update.status in {"completed", "failed"}:
                self._active_tool_calls.pop(update.tool_call_id, None)
            else:
                self._active_tool_calls[update.tool_call_id].update(update)

    async def request_permission(
        self,
        options: list[PermissionOption],
        session_id: str,
        tool_call: ToolCallUpdate,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        if self._permission_handler is None:
            # TODO: Route to a PendingAction-style type so the workflow caller
            # can surface the request to the user. Both PendingAction and this
            # would share a "prompt + options" shape. This will also apply to
            # CommonAgent once tool permission requests are needed there.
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
    async def run(self, input: str, session: Session) -> str:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class StdioAcpTransport(AcpTransport):
    command: list[str]

    _client: AcpClient = PrivateAttr(default=None)  # type: ignore[assignment]
    _conn: Any | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._client = AcpClient(permission_handler=self._handle_permission)

    async def _handle_permission(
        self, options: list[PermissionOption], tool_call: ToolCallUpdate
    ) -> RequestPermissionResponse:
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        # allow: prefer allow_once to avoid persisting changes to Claude's settings
        # allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
        # return RequestPermissionResponse(
        #     outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
        # )

    async def _ensure_connected(self) -> None:
        if self._conn is not None:
            return
        # spawn_agent_process takes (to_client, command_str, *args)
        cmd, *args = self.command
        cm = spawn_agent_process(self._client, cmd, *args)
        conn, _ = await cm.__aenter__()
        self._cm = cm
        self._conn = conn
        await conn.initialize(protocol_version=1)

    async def run(self, input: str, session: Session) -> str:
        await self._ensure_connected()
        assert self._conn is not None

        if session.session_id is None:
            new_session = await self._conn.new_session(cwd=os.getcwd(), mcp_servers=[])
            session.session_id = new_session.session_id

        self._client.reset()
        await self._conn.prompt(
            session_id=session.session_id,
            prompt=[text_block(input)],
        )
        return self._client.collected()

    async def close(self) -> None:
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None

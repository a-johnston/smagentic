import os
from abc import abstractmethod
from typing import Any

from acp import spawn_agent_process, text_block
from acp.interfaces import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AvailableCommandsUpdate,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    PermissionOption,
    RequestPermissionResponse,
    SessionInfoUpdate,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UsageUpdate,
    UserMessageChunk,
)
from pydantic import PrivateAttr

from smagentic.agents.session import Session
from smagentic.magic import MagicModel

log = __import__("logging").getLogger(__name__)


class _ResponseCollector:
    """Structural implementation of the ``acp.interfaces.Client`` protocol.

    Collects streamed agent response text from ``session_update``. All other
    protocol methods either raise ``NotImplementedError`` (unsupported operations)
    or are silent no-ops where the return value is ``None`` and no action is needed.
    """

    def __init__(self) -> None:
        self._parts: list[str] = []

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

    async def request_permission(
        self,
        options: list[PermissionOption],
        session_id: str,
        tool_call: ToolCallUpdate,
        **kwargs: Any,
    ) -> RequestPermissionResponse:
        # TODO: Route to a new PendingAction-style type that surfaces the permission request
        # to the workflow caller, analogous to how PendingAction surfaces user input prompts.
        # Both would share a "prompt + options" shape. This will also be relevant for
        # CommonAgent when tool permission requests are needed.
        raise NotImplementedError("ACP tool permission requests are not yet supported")

    async def write_text_file(
        self, content: str, path: str, session_id: str, **kwargs: Any
    ) -> None:
        raise NotImplementedError("ACP file write is not supported")

    async def read_text_file(self, path: str, session_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def create_terminal(self, command: str, session_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def terminal_output(self, session_id: str, terminal_id: str, **kwargs: Any) -> Any:
        raise NotImplementedError

    async def release_terminal(self, session_id: str, terminal_id: str, **kwargs: Any) -> None:
        pass

    async def wait_for_terminal_exit(self, session_id: str, terminal_id: str, **kwargs: Any) -> Any:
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

    _collector: _ResponseCollector = PrivateAttr(default_factory=_ResponseCollector)
    _conn: Any | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)

    async def _ensure_connected(self) -> None:
        if self._conn is not None:
            return
        # spawn_agent_process takes (to_client, command_str, *args)
        cmd, *args = self.command
        cm = spawn_agent_process(self._collector, cmd, *args)  # type: ignore[arg-type]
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

        self._collector.reset()
        await self._conn.prompt(
            session_id=session.session_id,
            prompt=[text_block(input)],
        )
        return self._collector.collected()

    async def close(self) -> None:
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None

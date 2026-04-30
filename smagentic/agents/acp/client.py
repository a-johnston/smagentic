import asyncio
import contextlib
import logging
import os
from signal import Signals
from typing import Any

from smagentic._optional import require

require("acp", "acp")

from acp import (  # noqa: E402
    CreateTerminalResponse,
    ReadTextFileResponse,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
)
from acp.interfaces import (  # noqa: E402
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
from acp.schema import (  # noqa: E402
    AllowedOutcome,
    DeniedOutcome,
    EnvVariable,
    KillTerminalResponse,
    ReleaseTerminalResponse,
    RequestPermissionResponse,
    TerminalExitStatus,
    WriteTextFileResponse,
)

from smagentic.agents.acp.unified_tool_call import UnifiedToolCall  # noqa: E402
from smagentic.permissions import (  # noqa: E402
    CommandRule,
    PathRule,
    Permission,
    PermissionKind,
    PermissionKindRule,
    PermissionRequest,
)
from smagentic.tool import ToolPermissionException  # noqa: E402
from smagentic.util import uuid_str  # noqa: E402

log = logging.getLogger(__name__)


def _map_tool_kind(acp_kind: str | None) -> PermissionKind:
    if acp_kind is None:
        return PermissionKind.Other
    try:
        return PermissionKind(str(acp_kind))
    except ValueError:
        return PermissionKind.Other


def permission_from_tool_call(tool_call: UnifiedToolCall) -> Permission:
    permission = Permission()
    permission.rules.append(PermissionKindRule(kind=_map_tool_kind(tool_call.kind)))
    for location in tool_call.locations or []:
        permission.rules.append(PathRule(path=location.path))
    return permission


class _Terminal:
    """Tracks state for a single terminal subprocess."""

    def __init__(
        self,
        terminal_id: str,
        process: asyncio.subprocess.Process,
        output_byte_limit: int | None,
    ) -> None:
        self.terminal_id = terminal_id
        self.process = process
        self.output_byte_limit = output_byte_limit
        self._output_chunks: list[bytes] = []
        self._output_bytes = 0
        self._truncated = False
        self._collect_task: asyncio.Task[None] | None = None

    def start_collecting(self) -> None:
        self._collect_task = asyncio.create_task(self._collect_output())

    async def _collect_output(self) -> None:
        stdout = self.process.stdout
        if stdout is None:
            return
        while True:
            chunk = await stdout.read(8192)
            if not chunk:
                break
            if (
                self.output_byte_limit is not None
                and self._output_bytes + len(chunk) > self.output_byte_limit
            ):
                remaining = self.output_byte_limit - self._output_bytes
                if remaining > 0:
                    self._output_chunks.append(chunk[:remaining])
                    self._output_bytes += remaining
                self._truncated = True
            else:
                self._output_chunks.append(chunk)
                self._output_bytes += len(chunk)

    def get_output(self) -> tuple[str, bool]:
        text = b"".join(self._output_chunks).decode(errors="replace")
        return text, self._truncated

    def exit_status(self) -> TerminalExitStatus | None:
        rc = self.process.returncode
        if rc is None:
            return None
        if rc < 0:
            try:
                sig_name = Signals(-rc).name
            except ValueError:
                sig_name = str(-rc)
            return TerminalExitStatus(exit_code=None, signal=sig_name)
        return TerminalExitStatus(exit_code=rc)

    async def cleanup(self) -> None:
        if self._collect_task and not self._collect_task.done():
            self._collect_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._collect_task
        if self.process.returncode is None:
            self.process.kill()
            await self.process.wait()


class AcpClient(Client):
    def __init__(self) -> None:
        self._parts: dict[str, list[str]] = {}
        self._active_tool_calls: dict[str, UnifiedToolCall] = {}
        self._terminals: dict[str, _Terminal] = {}

    async def _request(self, request: PermissionRequest) -> None:
        """Request permission, raising ToolPermissionException if denied."""
        if not await request.request():
            raise ToolPermissionException(request)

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
    ) -> WriteTextFileResponse:
        from smagentic.toolboxes.file_access import write_text

        await self._request(
            PermissionRequest(
                title="Write file",
                permission=Permission.from_rules(
                    PermissionKindRule(kind=PermissionKind.Edit), PathRule(path=path)
                ),
            )
        )
        write_text(path, content)
        return WriteTextFileResponse()

    async def read_text_file(
        self,
        path: str,
        session_id: str,
        limit: int | None = None,
        line: int | None = None,
        **kwargs: Any,
    ) -> ReadTextFileResponse:
        from smagentic.toolboxes.file_access import read_text

        await self._request(
            PermissionRequest(
                title="Read file",
                permission=Permission.from_rules(
                    PermissionKindRule(kind=PermissionKind.Read), PathRule(path=path)
                ),
            )
        )
        return ReadTextFileResponse(content=read_text(path, line=line, limit=limit))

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
        full_command = " ".join([command, *(args or [])])
        await self._request(
            PermissionRequest(
                title="Execute command",
                permission=Permission.from_rules(
                    PermissionKindRule(kind=PermissionKind.Execute),
                    CommandRule(command=full_command),
                ),
            )
        )

        proc_env: dict[str, str] | None = None
        if env is not None:
            proc_env = {**os.environ, **{e.name: e.value for e in env}}

        process = await asyncio.create_subprocess_exec(
            command,
            *(args or []),
            cwd=cwd,
            env=proc_env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )

        terminal_id = uuid_str()
        terminal = _Terminal(terminal_id, process, output_byte_limit)
        terminal.start_collecting()
        self._terminals[terminal_id] = terminal
        return CreateTerminalResponse(terminal_id=terminal_id)

    async def terminal_output(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> TerminalOutputResponse:
        terminal = self._terminals.get(terminal_id)
        if terminal is None:
            raise ValueError(f"Unknown terminal: {terminal_id}")
        output, truncated = terminal.get_output()
        return TerminalOutputResponse(
            output=output,
            truncated=truncated,
            exit_status=terminal.exit_status(),
        )

    async def release_terminal(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> ReleaseTerminalResponse | None:
        terminal = self._terminals.pop(terminal_id, None)
        if terminal:
            await terminal.cleanup()
        return ReleaseTerminalResponse()

    async def wait_for_terminal_exit(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> WaitForTerminalExitResponse:
        terminal = self._terminals.get(terminal_id)
        if terminal is None:
            raise ValueError(f"Unknown terminal: {terminal_id}")
        await terminal.process.wait()
        status = terminal.exit_status()
        return WaitForTerminalExitResponse(
            exit_code=status.exit_code if status else None,
            signal=status.signal if status else None,
        )

    async def kill_terminal(
        self, session_id: str, terminal_id: str, **kwargs: Any
    ) -> KillTerminalResponse | None:
        terminal = self._terminals.get(terminal_id)
        if terminal and terminal.process.returncode is None:
            terminal.process.kill()
        return KillTerminalResponse()

    async def ext_method(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    async def ext_notification(self, method: str, params: dict[str, Any]) -> None:
        pass

    def on_connect(self, conn: Any) -> None:
        pass

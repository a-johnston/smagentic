import asyncio
import collections
import contextlib
import logging
import os
from collections.abc import Awaitable
from contextlib import AsyncExitStack
from typing import Any, Self, cast

from acp import PROTOCOL_VERSION, Client, spawn_agent_process
from acp.router import Route
from acp.schema import (
    AgentMessageChunk,
    AllowedOutcome,
    ClientCapabilities,
    DeniedOutcome,
    HttpHeader,
    HttpMcpServer,
    Implementation,
    NewSessionResponse,
    PermissionOption,
    RequestPermissionResponse,
    SessionConfigOptionSelect,
    TextContentBlock,
)

from smagentic.acp.options import choose_option

log = logging.getLogger(__name__)

BYPASS_MODE = "bypassPermissions"
AUTH_STATUS = "auth/status_update"
_STDERR_LINES = 40


class AcpSessionError(RuntimeError):
    """The ACP agent failed: its process exited or the connection broke."""


class _Client:
    """The client side of the connection. Methods not defined here (fs, terminal, ...) are
    answered with method_not_found by the ACP router."""

    def __init__(self) -> None:
        self._text: dict[str, list[str]] = collections.defaultdict(list)

    def take_text(self, session_id: str) -> str:
        return "".join(self._text.pop(session_id, []))

    async def session_update(self, session_id: str, update: Any, **_: Any) -> None:
        if isinstance(update, AgentMessageChunk) and isinstance(update.content, TextContentBlock):
            self._text[session_id].append(update.content.text)

    async def request_permission(
        self, session_id: str, tool_call: Any, options: list[PermissionOption], **_: Any
    ) -> RequestPermissionResponse:
        # The container is the boundary: allow whatever is asked, without keeping a record.
        for option in options:
            if option.kind in ("allow_once", "allow_always"):
                return RequestPermissionResponse(
                    outcome=AllowedOutcome(outcome="selected", option_id=option.option_id)
                )
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))


def _selects(options: list[Any] | None) -> list[SessionConfigOptionSelect]:
    return [o for o in options or [] if isinstance(o, SessionConfigOptionSelect)]


class AcpSession:
    """One ACP agent process with one session, driven turn by turn."""

    def __init__(
        self, stack: AsyncExitStack, conn: Any, process: asyncio.subprocess.Process, client: _Client
    ) -> None:
        self._stack = stack
        self._conn = conn
        self._process = process
        self._client = client
        self._stderr: collections.deque[str] = collections.deque(maxlen=_STDERR_LINES)
        self._stderr_task: asyncio.Task[None] | None = None
        self.session_id = ""
        self.auth_state: str | None = None
        """The harness's login state, if it reports one (claude-agent-acp: "authenticated")."""

    @classmethod
    async def open(
        cls,
        command: list[str],
        *,
        cwd: str,
        mcp_url: str,
        token: str,
        model: str | None,
        effort: str | None,
    ) -> Self:
        stack = AsyncExitStack()
        client = _Client()
        try:
            conn, process = await stack.enter_async_context(
                # Deliberately partial: unimplemented methods answer method_not_found.
                spawn_agent_process(
                    cast(Client, client), command[0], *command[1:], env=dict(os.environ)
                )
            )
            session = cls(stack, conn, process, client)
            session._route_auth_status()
            session._start_stderr_drain()
        except BaseException:
            await stack.aclose()
            raise
        try:
            await session._start(cwd=cwd, mcp_url=mcp_url, token=token, model=model, effort=effort)
        except BaseException:
            await session.close()
            raise
        return session

    async def _start(
        self, *, cwd: str, mcp_url: str, token: str, model: str | None, effort: str | None
    ) -> None:
        await self._call(
            self._conn.initialize(
                protocol_version=PROTOCOL_VERSION,
                client_capabilities=ClientCapabilities(),
                client_info=Implementation(name="smagentic", version="0.1.0"),
            ),
            "initialize",
        )
        server = HttpMcpServer(
            type="http",
            name="smagentic",
            url=mcp_url,
            headers=[HttpHeader(name="Authorization", value=f"Bearer {token}")],
        )
        response: NewSessionResponse = await self._call(
            self._conn.new_session(cwd=cwd, mcp_servers=[server]), "session/new"
        )
        self.session_id = response.session_id
        options = _selects(response.config_options)

        if response.modes and any(m.id == BYPASS_MODE for m in response.modes.available_modes):
            await self._call(
                self._conn.set_session_mode(session_id=self.session_id, mode_id=BYPASS_MODE),
                "session/set_mode",
            )
        else:
            with contextlib.suppress(ValueError):
                config_id, value = choose_option(options, "mode", BYPASS_MODE)
                options = await self._set_option(config_id, value, options)

        for category, wanted in (("model", model), ("thought_level", effort)):
            if wanted is not None:
                config_id, value = choose_option(options, category, wanted)
                options = await self._set_option(config_id, value, options)

    async def _set_option(
        self, config_id: str, value: str, options: list[SessionConfigOptionSelect]
    ) -> list[SessionConfigOptionSelect]:
        response = await self._call(
            self._conn.set_config_option(
                config_id=config_id, session_id=self.session_id, value=value
            ),
            "session/set_config_option",
        )
        # Options can change with the selection (e.g. thinking levels per model).
        return _selects(response.config_options) if response is not None else options

    def _route_auth_status(self) -> None:
        """Handle claude-agent-acp's `auth/status_update` notification. It isn't in the ACP schema
        and has no `_` extension prefix, so the router would otherwise log every one as an error.
        The router has no public hook for it; the route is added on the (pinned) library's
        connection directly, before anything is sent."""
        try:
            router = self._conn._conn._handler
        except AttributeError:
            log.debug("Cannot route auth/status_update on this acp version")
            return
        router.add_route(Route(method=AUTH_STATUS, func=self._auth_status, kind="notification"))

    async def _auth_status(self, params: Any) -> None:
        # Only the state: the params also carry account details such as the login email.
        state = params.get("state") if isinstance(params, dict) else None
        self.auth_state = state if isinstance(state, str) else None
        if self.auth_state == "authenticated":
            log.debug("Harness is authenticated")
        else:
            log.warning("Harness reports auth state %r; it may need logging in", self.auth_state)

    def _start_stderr_drain(self) -> None:
        stream = self._process.stderr
        if stream is None:
            return

        async def drain() -> None:
            while line := await stream.readline():
                text = line.decode(errors="replace").rstrip()
                self._stderr.append(text)
                log.debug("agent stderr: %s", text)

        self._stderr_task = asyncio.create_task(drain())

    def _exit_error(self, what: str) -> AcpSessionError:
        detail = "\n".join(self._stderr)
        message = f"agent process exited with code {self._process.returncode} during {what}"
        return AcpSessionError(f"{message}:\n{detail}" if detail else message)

    async def _call[T](self, request: Awaitable[T], what: str) -> T:
        """Await an ACP request, failing fast if the agent process exits first."""
        if self._process.returncode is not None:
            if asyncio.iscoroutine(request):
                request.close()
            raise self._exit_error(what)
        request_task = asyncio.ensure_future(request)
        exit_task = asyncio.ensure_future(self._process.wait())
        try:
            done, _ = await asyncio.wait(
                {request_task, exit_task}, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            exit_task.cancel()
            if not request_task.done():
                request_task.cancel()
        if request_task in done:
            try:
                return request_task.result()
            except AcpSessionError:
                raise
            except Exception as exc:
                if self._process.returncode is not None:
                    raise self._exit_error(what) from exc
                if isinstance(exc, (ConnectionError, EOFError, asyncio.IncompleteReadError)):
                    raise AcpSessionError(f"ACP connection closed during {what}: {exc}") from exc
                raise
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await request_task
        if self._stderr_task is not None:
            # Give the drain a moment to collect the agent's last words.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(self._stderr_task), timeout=0.5)
        raise self._exit_error(what)

    @property
    def alive(self) -> bool:
        return self._process.returncode is None

    async def prompt(self, text: str) -> str:
        """Send one prompt and return the turn's agent message text."""
        self._client.take_text(self.session_id)
        await self._call(
            self._conn.prompt(
                session_id=self.session_id, prompt=[TextContentBlock(type="text", text=text)]
            ),
            "the turn",
        )
        return self._client.take_text(self.session_id)

    async def close(self) -> None:
        try:
            await self._stack.aclose()
        except Exception:
            log.exception("Error closing ACP session")
        if self._stderr_task is not None:
            self._stderr_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._stderr_task

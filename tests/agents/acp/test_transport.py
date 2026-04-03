import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from acp.interfaces import PermissionOption, ToolCallUpdate
from acp.schema import (
    AllowedOutcome,
    DeniedOutcome,
    PermissionOptionKind,
    RequestPermissionResponse,
)

from smagentic.agents.acp.transport import AcpClient, PermissionPrompt, StdioAcpTransport
from smagentic.agents.permissions import ExecutePermission, Permissions, ReadPermission
from smagentic.agents.session import Session
from smagentic.tool import ToolKind

_spawn_agent_process = "smagentic.agents.acp.transport.spawn_agent_process"


def _make_mock_conn(session_id: str = "test-session-id") -> MagicMock:
    conn = MagicMock()
    conn.initialize = AsyncMock()
    conn.new_session = AsyncMock(return_value=MagicMock(session_id=session_id))
    conn.prompt = AsyncMock()
    return conn


def _make_spawn_cm(conn: MagicMock) -> MagicMock:
    """Async context manager that yields (conn, mock_proc)."""
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=(conn, MagicMock()))
    cm.__aexit__ = AsyncMock(return_value=None)
    return cm


def test_stdio_transport_type_discriminator():
    t = StdioAcpTransport(command=["node", "agent.js"])
    assert t.model_dump()["type"] == "stdio"


async def test_stdio_run_initializes_on_first_call():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    conn.initialize.assert_awaited_once_with(protocol_version=1)


async def test_stdio_run_creates_session_on_first_call():
    conn = _make_mock_conn(session_id="sess-abc")
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    conn.new_session.assert_awaited_once()
    assert session.session_id == "sess-abc"


async def test_stdio_run_reuses_session_on_second_call():
    conn = _make_mock_conn(session_id="sess-abc")
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session(session_id="sess-abc")  # already initialized
        await transport.run("second call", session)

    conn.new_session.assert_not_awaited()


async def test_stdio_run_does_not_reinitialize_on_second_call():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("first", session)
        await transport.run("second", session)

    assert conn.initialize.await_count == 1
    assert cm.__aenter__.await_count == 1


async def test_stdio_run_sends_prompt():
    conn = _make_mock_conn(session_id="sess-1")
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("do the thing", session)

    conn.prompt.assert_awaited_once()
    call_kwargs = conn.prompt.call_args.kwargs
    assert call_kwargs["session_id"] == "sess-1"
    # prompt is a list containing a text_block
    assert len(call_kwargs["prompt"]) == 1


async def test_stdio_close_exits_context_manager():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)
        await transport.close()

    cm.__aexit__.assert_awaited_once_with(None, None, None)


async def test_stdio_close_is_safe_before_connect():
    transport = StdioAcpTransport(command=["node", "agent.js"])
    await transport.close()  # must not raise


def _make_permission_options(*kinds: PermissionOptionKind) -> list[PermissionOption]:
    return [
        PermissionOption(kind=kind, name=kind.replace("_", " "), option_id=f"opt-{kind}")
        for kind in kinds
    ]


# async def test_allow_mode_approves_with_allow_once():
#     transport = StdioAcpTransport(command=["node", "agent.js"])
#     options = _make_permission_options("allow_once", "allow_always", "reject_once")
#     tool_call = MagicMock(spec=ToolCallUpdate)

#     response = await transport._handle_permission(options, tool_call)

#     assert isinstance(response.outcome, AllowedOutcome)
#     assert response.outcome.option_id == "opt-allow_once"


# async def test_allow_mode_falls_back_when_no_allow_once():
#     transport = StdioAcpTransport(command=["node", "agent.js"])
#     options = _make_permission_options("allow_always", "reject_once")
#     tool_call = MagicMock(spec=ToolCallUpdate)

#     response = await transport._handle_permission(options, tool_call)

#     assert isinstance(response.outcome, AllowedOutcome)
#     assert response.outcome.option_id == "opt-allow_always"


async def test_default_denied_outcome():
    transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="deny")
    options = _make_permission_options("allow_once", "reject_once")
    tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-0")

    response = await transport._handle_permission(options, tool_call)

    assert isinstance(response.outcome, DeniedOutcome)


async def test_collector_without_handler_raises():
    with pytest.raises(NotImplementedError):
        await AcpClient().request_permission(options=[], session_id="s", tool_call=MagicMock())


async def test_collector_calls_permission_handler():
    expected = RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
    handler = AsyncMock(return_value=expected)
    collector = AcpClient(permission_handler=handler)
    options = _make_permission_options("allow_once")
    tool_call = MagicMock(spec=ToolCallUpdate)

    result = await collector.request_permission(options, session_id="s", tool_call=tool_call)

    handler.assert_awaited_once_with(options, tool_call)
    assert result is expected


def _make_options(*kinds: PermissionOptionKind) -> list[PermissionOption]:
    return [PermissionOption(kind=k, name=k.replace("_", " "), option_id=f"opt-{k}") for k in kinds]


def _make_tool_call_update(tool_call_id: str = "tc-1", kind: str = "execute") -> MagicMock:
    return MagicMock(spec=ToolCallUpdate, tool_call_id=tool_call_id, kind=kind)


async def test_map_tool_kind_known():
    from smagentic.agents.acp.transport import _map_tool_kind

    assert _map_tool_kind("read") == ToolKind.Read
    assert _map_tool_kind("execute") == ToolKind.Execute
    assert _map_tool_kind("edit") == ToolKind.Edit


async def test_map_tool_kind_unknown_maps_to_other():
    from smagentic.agents.acp.transport import _map_tool_kind

    assert _map_tool_kind("think") == ToolKind.Other
    assert _map_tool_kind("switch_mode") == ToolKind.Other
    assert _map_tool_kind(None) == ToolKind.Other


async def test_permission_prompt_resolve_calls_handler():
    called_with: list[str | None] = []
    prompt = PermissionPrompt(
        permission_id="perm-1",
        title="Bash",
        kind=ToolKind.Execute,
        options=_make_options("allow_once"),
        tool_call=_make_tool_call_update(),
        _resolve=lambda opt: called_with.append(opt),
    )
    prompt.resolve("opt-allow_once")
    assert called_with == ["opt-allow_once"]


async def test_permission_prompt_without_handler_raises():
    prompt = PermissionPrompt(
        permission_id="p",
        title="",
        kind=ToolKind.Other,
        options=[],
        tool_call=_make_tool_call_update(),
    )
    with pytest.raises(RuntimeError, match="no resolve handler"):
        prompt.resolve()


async def test_handle_permission_policy_allow():
    """Policy allow bypasses permission_mode."""
    transport = StdioAcpTransport(command=["x"], permission_mode="deny")
    session = Session(permissions=Permissions(permissions=[ReadPermission(allowed=True)]))
    transport._current_session = session
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "read")

    result = await transport._handle_permission(options, tool_call)
    assert isinstance(result.outcome, AllowedOutcome)


async def test_handle_permission_policy_deny():
    """Policy deny bypasses permission_mode."""
    transport = StdioAcpTransport(command=["x"], permission_mode="allow")
    session = Session(permissions=Permissions(permissions=[ExecutePermission(allowed=False)]))
    transport._current_session = session
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    result = await transport._handle_permission(options, tool_call)
    assert isinstance(result.outcome, DeniedOutcome)


async def test_handle_permission_prompt_mode_creates_future():
    """In prompt mode with no policy match, _handle_permission awaits a Future."""
    transport = StdioAcpTransport(command=["x"], permission_mode="prompt")
    session = Session()
    transport._current_session = session
    options = _make_options("allow_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    task = asyncio.create_task(transport._handle_permission(options, tool_call))
    await asyncio.sleep(0)

    assert not task.done()
    assert transport._pending_permission is not None
    assert transport._permission_event.is_set()
    prompt = transport._pending_permission_request
    assert prompt is not None
    assert prompt.kind == ToolKind.Execute

    # Resolve and verify
    transport._pending_permission.set_result(
        RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id="opt-allow_once")
        )
    )
    result = await task
    assert isinstance(result.outcome, AllowedOutcome)


async def test_resolve_permission_fulfils_future_and_clears_state():
    transport = StdioAcpTransport(command=["x"], permission_mode="prompt")
    loop = asyncio.get_running_loop()
    transport._pending_permission = loop.create_future()
    transport._pending_permission_request = MagicMock()
    transport._permission_event.set()

    response = RequestPermissionResponse(
        outcome=AllowedOutcome(outcome="selected", option_id="opt-1")
    )
    transport.resolve_permission(response)

    assert transport._pending_permission is None
    assert transport._pending_permission_request is None
    assert not transport._permission_event.is_set()

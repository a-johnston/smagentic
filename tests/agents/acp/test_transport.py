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

from smagentic.agents.acp.transport import AcpClient, StdioAcpTransport
from smagentic.agents.permissions import (
    ExecutePermission,
    KindPermission,
    Permissions,
    ReadPermission,
)
from smagentic.agents.session import Session
from smagentic.messages import PermissionPrompt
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

    handler.assert_awaited_once_with(options, "s", tool_call)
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


async def test_handle_permission_no_policy_enqueues_prompt():
    transport = StdioAcpTransport(command=["x"])
    session = Session()
    transport._sessions["s1"] = session
    transport._permission_queues["s1"] = asyncio.Queue()
    options = _make_options("allow_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    task = asyncio.create_task(transport._handle_permission(options, "s1", tool_call))
    await asyncio.sleep(0)

    assert not task.done()
    assert "tc-1" in transport._pending_permissions

    prompt = transport._permission_queues["s1"].get_nowait()
    assert isinstance(prompt, PermissionPrompt)
    assert prompt.tool_call_id == "tc-1"
    assert isinstance(prompt.permission, KindPermission)
    assert prompt.permission.kind == ToolKind.Execute
    assert prompt.permission.allowed is False

    transport.resolve_permission("tc-1", True)
    result = await task
    assert isinstance(result.outcome, AllowedOutcome)


async def test_handle_permission_no_policy_deny_resolves_denied():
    transport = StdioAcpTransport(command=["x"])
    session = Session()
    transport._sessions["s1"] = session
    transport._permission_queues["s1"] = asyncio.Queue()
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-2", "execute")

    task = asyncio.create_task(transport._handle_permission(options, "s1", tool_call))
    await asyncio.sleep(0)

    transport.resolve_permission("tc-2", False)
    result = await task
    assert isinstance(result.outcome, DeniedOutcome)


async def test_handle_permission_policy_allow():
    transport = StdioAcpTransport(command=["x"])
    session = Session(permissions=Permissions(permissions=[ReadPermission(allowed=True)]))
    transport._sessions["s1"] = session
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "read")

    result = await transport._handle_permission(options, "s1", tool_call)
    assert isinstance(result.outcome, AllowedOutcome)


async def test_handle_permission_policy_deny():
    transport = StdioAcpTransport(command=["x"])
    session = Session(permissions=Permissions(permissions=[ExecutePermission(allowed=False)]))
    transport._sessions["s1"] = session
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    result = await transport._handle_permission(options, "s1", tool_call)
    assert isinstance(result.outcome, DeniedOutcome)


async def test_resolve_permission_pops_from_dict():
    transport = StdioAcpTransport(command=["x"])
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    transport._pending_permissions["tc-1"] = future

    transport.resolve_permission("tc-1", True)

    assert future.done()
    assert future.result() is True
    assert "tc-1" not in transport._pending_permissions


async def test_resolve_permission_unknown_id_is_noop():
    transport = StdioAcpTransport(command=["x"])
    transport.resolve_permission("no-such-id", True)  # must not raise


async def test_concurrent_sessions_isolate_permission_queues():
    """Two sessions on the same transport get independent permission queues."""
    transport = StdioAcpTransport(command=["x"])
    s1 = Session(session_id="s1")
    s2 = Session(session_id="s2")
    transport._sessions["s1"] = s1
    transport._sessions["s2"] = s2
    transport._permission_queues["s1"] = asyncio.Queue()
    transport._permission_queues["s2"] = asyncio.Queue()

    options = _make_options("allow_once")
    tc1 = _make_tool_call_update("tc-s1", "execute")
    tc2 = _make_tool_call_update("tc-s2", "read")

    # Fire both permission handlers concurrently
    task1 = asyncio.create_task(transport._handle_permission(options, "s1", tc1))
    task2 = asyncio.create_task(transport._handle_permission(options, "s2", tc2))
    await asyncio.sleep(0)

    # Each session's queue gets only its own prompt
    p1 = transport._permission_queues["s1"].get_nowait()
    p2 = transport._permission_queues["s2"].get_nowait()
    assert p1.tool_call_id == "tc-s1"
    assert p2.tool_call_id == "tc-s2"

    # Queues are empty — no cross-contamination
    assert transport._permission_queues["s1"].empty()
    assert transport._permission_queues["s2"].empty()

    # Resolve independently
    transport.resolve_permission("tc-s1", True)
    transport.resolve_permission("tc-s2", False)
    r1 = await task1
    r2 = await task2
    assert isinstance(r1.outcome, AllowedOutcome)
    assert isinstance(r2.outcome, DeniedOutcome)

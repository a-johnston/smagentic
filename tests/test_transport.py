from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from acp.interfaces import PermissionOption, ToolCallUpdate
from acp.schema import AllowedOutcome, DeniedOutcome, PermissionOptionKind

from smagentic.agents.acp.transport import StdioAcpTransport
from smagentic.agents.session import Session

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


async def test_allow_mode_approves_with_allow_once():
    transport = StdioAcpTransport(command=["node", "agent.js"])
    options = _make_permission_options("allow_once", "allow_always", "reject_once")
    tool_call = MagicMock(spec=ToolCallUpdate)

    response = await transport._handle_permission(options, tool_call)

    assert isinstance(response.outcome, AllowedOutcome)
    assert response.outcome.option_id == "opt-allow_once"


async def test_allow_mode_falls_back_when_no_allow_once():
    transport = StdioAcpTransport(command=["node", "agent.js"])
    options = _make_permission_options("allow_always", "reject_once")
    tool_call = MagicMock(spec=ToolCallUpdate)

    response = await transport._handle_permission(options, tool_call)

    assert isinstance(response.outcome, AllowedOutcome)
    assert response.outcome.option_id == "opt-allow_always"


async def test_deny_mode_returns_denied_outcome():
    transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="deny")
    options = _make_permission_options("allow_once", "reject_once")
    tool_call = MagicMock(spec=ToolCallUpdate)

    response = await transport._handle_permission(options, tool_call)

    assert isinstance(response.outcome, DeniedOutcome)


async def test_collector_without_handler_raises():
    from smagentic.agents.acp.transport import _ResponseCollector

    collector = _ResponseCollector()  # no handler
    with pytest.raises(NotImplementedError):
        await collector.request_permission(options=[], session_id="s", tool_call=MagicMock())


async def test_collector_calls_permission_handler():
    from acp.interfaces import RequestPermissionResponse

    from smagentic.agents.acp.transport import _ResponseCollector

    expected = RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
    handler = AsyncMock(return_value=expected)
    collector = _ResponseCollector(permission_handler=handler)
    options = _make_permission_options("allow_once")
    tool_call = MagicMock(spec=ToolCallUpdate)

    result = await collector.request_permission(options, session_id="s", tool_call=tool_call)

    handler.assert_awaited_once_with(options, tool_call)
    assert result is expected

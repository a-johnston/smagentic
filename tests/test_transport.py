from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from smagentic.agents.transport import StdioAcpTransport
from smagentic.session import Session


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

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    conn.initialize.assert_awaited_once_with(protocol_version=1)


async def test_stdio_run_creates_session_on_first_call():
    conn = _make_mock_conn(session_id="sess-abc")
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    conn.new_session.assert_awaited_once()
    assert session.session_id == "sess-abc"


async def test_stdio_run_reuses_session_on_second_call():
    conn = _make_mock_conn(session_id="sess-abc")
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session(session_id="sess-abc")  # already initialized
        await transport.run("second call", session)

    conn.new_session.assert_not_awaited()


async def test_stdio_run_does_not_reinitialize_on_second_call():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("first", session)
        await transport.run("second", session)

    assert conn.initialize.await_count == 1
    assert cm.__aenter__.await_count == 1


async def test_stdio_run_sends_prompt():
    conn = _make_mock_conn(session_id="sess-1")
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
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

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)
        await transport.close()

    cm.__aexit__.assert_awaited_once_with(None, None, None)


async def test_stdio_close_is_safe_before_connect():
    transport = StdioAcpTransport(command=["node", "agent.js"])
    await transport.close()  # must not raise


async def test_stdio_request_permission_raises():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    with pytest.raises(NotImplementedError):
        await transport._collector.request_permission(options=None, session_id="s", tool_call=None)  # type: ignore[arg-type]

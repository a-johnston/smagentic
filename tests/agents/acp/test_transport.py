import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from acp.interfaces import PermissionOption, ToolCallUpdate
from acp.schema import (
    AllowedOutcome,
    DeniedOutcome,
    PermissionOptionKind,
)
from acp.schema import ToolKind as AcpToolKind

from smagentic.agents.acp.client import AcpClient, _map_tool_kind
from smagentic.agents.acp.transport import StdioAcpTransport
from smagentic.agents.session import Session
from smagentic.context import AppContext, TaskContext, use_app_context, use_task_context
from smagentic.permissions import (
    LabeledPermission,
    Permission,
    PermissionKind,
    PermissionKindRule,
    PermissionResponse,
    Permissions,
)
from smagentic.task import PendingTaskStep, Task

_spawn_agent_process = "acp.spawn_agent_process"


def _make_mock_conn(session_id: str = "test-session-id") -> MagicMock:
    conn = MagicMock()
    conn.initialize = AsyncMock()
    conn.new_session = AsyncMock(return_value=MagicMock(session_id=session_id))
    conn.close_session = AsyncMock(return_value=None)
    conn.prompt = AsyncMock()
    return conn


def _make_spawn_cm(conn: MagicMock) -> MagicMock:
    """Async context manager that yields (conn, mock_proc)."""
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=(conn, MagicMock()))
    cm.__aexit__ = AsyncMock(return_value=None)
    return cm


def _make_task() -> Task[PendingTaskStep]:
    return Task.create("test", "msg").map_step(lambda s: s.next_step("state"))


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


async def test_stdio_run_reuses_session_on_second_call():
    conn = _make_mock_conn(session_id="sess-abc")
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])

        # First call initializes session
        session = Session()
        await transport.run("hello", session)
        conn.new_session.assert_awaited_once()
        conn.reset_mock()
        assert session.session_id == "sess-abc"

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


def _make_options(*kinds: PermissionOptionKind) -> list[PermissionOption]:
    return [PermissionOption(kind=k, name=k.replace("_", " "), option_id=f"opt-{k}") for k in kinds]


def _make_tool_call_update(
    tool_call_id: str = "tc-1", kind: AcpToolKind = "execute"
) -> ToolCallUpdate:
    return ToolCallUpdate(tool_call_id=tool_call_id, kind=kind)


async def test_map_tool_kind_known():
    assert _map_tool_kind("read") == PermissionKind.Read
    assert _map_tool_kind("execute") == PermissionKind.Execute
    assert _map_tool_kind("edit") == PermissionKind.Edit


async def test_map_tool_kind_unknown_maps_to_other():
    assert _map_tool_kind("think") == PermissionKind.Other
    assert _map_tool_kind("switch_mode") == PermissionKind.Other
    assert _map_tool_kind(None) == PermissionKind.Other


async def test_handle_permission_no_policy_creates_pending_prompt():
    """When no policy matches, _handle_permission creates a pending permission prompt
    in AppContext and awaits resolution."""
    task = _make_task()
    app_ctx = AppContext.create()
    task_ctx = TaskContext(task=task, role="agent")

    client = AcpClient()
    options = _make_options("allow_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    with use_app_context(app_ctx), use_task_context(task_ctx):
        handler_task = asyncio.create_task(client.request_permission(options, "s1", tool_call))
        await asyncio.sleep(0)

        # A pending permission should have been registered
        assert len(app_ctx.pending_permissions) == 1
        prompt = next(iter(app_ctx.pending_permissions.values()))
        assert any(isinstance(r, PermissionKindRule) for r in prompt.request.permission.rules)
        assert prompt._future is not None

        # Resolve the permission
        prompt._future.set_result(
            PermissionResponse(
                permission=LabeledPermission(permission=prompt.request.permission, allowed=True),
                persist=False,
            )
        )
        result = await handler_task
        assert isinstance(result.outcome, AllowedOutcome)

        # Prompt should be cleaned up
        assert len(app_ctx.pending_permissions) == 0


async def test_handle_permission_request_deny_returns_denied():
    """Denying a permission via future returns DeniedOutcome to ACP."""
    task = _make_task()
    app_ctx = AppContext.create()
    task_ctx = TaskContext(task=task, role="agent")

    client = AcpClient()
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-2", "execute")

    with use_app_context(app_ctx), use_task_context(task_ctx):
        handler_task = asyncio.create_task(client.request_permission(options, "s1", tool_call))
        await asyncio.sleep(0)

        prompt = next(iter(app_ctx.pending_permissions.values()))
        assert prompt._future is not None
        prompt._future.set_result(
            PermissionResponse(
                permission=LabeledPermission(permission=prompt.request.permission, allowed=False),
                persist=False,
            )
        )
        result = await handler_task
        assert isinstance(result.outcome, DeniedOutcome)


async def test_handle_permission_policy_allow_skips_prompt():
    """When the task's accumulated permissions match, no prompt is created."""
    task = _make_task()
    task.role_permissions["agent"] = Permissions(
        permissions=[
            LabeledPermission(
                permission=Permission.from_rules(PermissionKindRule(kind=PermissionKind.Read)),
                allowed=True,
            )
        ]
    )

    client = AcpClient()
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "read")

    with use_task_context(TaskContext(task=task, role="agent")):
        result = await client.request_permission(options, "s1", tool_call)
        assert isinstance(result.outcome, AllowedOutcome)


async def test_handle_permission_policy_deny_skips_prompt():
    """When the task's accumulated permissions deny, no prompt is created."""
    task = _make_task()
    permission = Permission.from_rules(PermissionKindRule(kind=PermissionKind.Execute))
    task.role_permissions["agent"] = Permissions(permissions=[permission.label(allowed=False)])

    client = AcpClient()
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    with use_task_context(TaskContext(task=task, role="agent")):
        result = await client.request_permission(options, "s1", tool_call)
        assert isinstance(result.outcome, DeniedOutcome)


async def test_handle_permission_persist_adds_to_task():
    """When persist=True in the response, the permission is added to the task."""
    task = _make_task()
    app_ctx = AppContext.create()
    task_ctx = TaskContext(task=task, role="agent")

    client = AcpClient()
    options = _make_options("allow_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    with use_app_context(app_ctx), use_task_context(task_ctx):
        handler_task = asyncio.create_task(client.request_permission(options, "s1", tool_call))
        await asyncio.sleep(0)

        prompt = next(iter(app_ctx.pending_permissions.values()))
        assert prompt._future is not None
        prompt._future.set_result(prompt.request.respond(allowed=True, persist=True))
        await handler_task

        # Permission should be persisted on the task
        assert "agent" in task.role_permissions
        perms = task.role_permissions["agent"].permissions
        assert len(perms) == 1
        assert perms[0].allowed is True

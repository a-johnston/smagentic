from smagentic.agents.permissions import (
    KindPermission,
    PermissionRequest,
    Permissions,
    ReadPermission,
)
from smagentic.tool import ToolKind


def _req(kind: ToolKind) -> PermissionRequest:
    return PermissionRequest(tool_kind=kind)


def test_kind_permission_matches_exact_kind():
    p = KindPermission(kind=ToolKind.Read, allowed=True)
    assert p.matches(_req(ToolKind.Read))
    assert not p.matches(_req(ToolKind.Execute))


def test_read_permission_matches_read():
    p = ReadPermission(allowed=True)
    assert p.matches(_req(ToolKind.Read))
    assert not p.matches(_req(ToolKind.Edit))


def test_edit_permission_matches_edit():
    from smagentic.agents.permissions import EditPermission

    p = EditPermission(allowed=True)
    assert p.matches(_req(ToolKind.Edit))
    assert not p.matches(_req(ToolKind.Read))


def test_execute_permission_matches_execute():
    from smagentic.agents.permissions import ExecutePermission

    p = ExecutePermission(allowed=True)
    assert p.matches(_req(ToolKind.Execute))
    assert not p.matches(_req(ToolKind.Read))


def test_permissions_test_returns_none_when_empty():
    perms = Permissions()
    assert perms.test(_req(ToolKind.Read)) is None


def test_permissions_test_last_matching_wins():
    perms = Permissions(
        permissions=[
            KindPermission(kind=ToolKind.Read, allowed=True),
            KindPermission(kind=ToolKind.Read, allowed=False),
        ]
    )
    assert perms.test(_req(ToolKind.Read)) is False


def test_permissions_test_non_matching_skipped():
    perms = Permissions(
        permissions=[
            KindPermission(kind=ToolKind.Execute, allowed=False),
            KindPermission(kind=ToolKind.Read, allowed=True),
        ]
    )
    assert perms.test(_req(ToolKind.Read)) is True
    assert perms.test(_req(ToolKind.Execute)) is False
    assert perms.test(_req(ToolKind.Fetch)) is None

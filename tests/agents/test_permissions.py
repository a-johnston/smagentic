from smagentic.agents.permissions import (
    EditPermission,
    ExecutePermission,
    KindPermission,
    PathPermission,
    Permissions,
    ReadPermission,
)
from smagentic.tool import ToolKind


def test_kind_permission_matches_exact_kind():
    p = KindPermission(kind=ToolKind.Read, allowed=True)
    assert p.matches(KindPermission(kind=ToolKind.Read, allowed=False))
    assert not p.matches(KindPermission(kind=ToolKind.Execute, allowed=False))


def test_kind_permission_matches_path_permission_by_kind():
    """A broad KindPermission should match a PathPermission with the same kind."""
    p = KindPermission(kind=ToolKind.Read, allowed=True)
    assert p.matches(PathPermission(path="/foo/bar.txt", kind=ToolKind.Read, allowed=False))
    assert not p.matches(PathPermission(path="/foo/bar.txt", kind=ToolKind.Edit, allowed=False))


def test_read_permission_matches_read():
    p = ReadPermission(allowed=True)
    assert p.matches(KindPermission(kind=ToolKind.Read, allowed=False))
    assert not p.matches(KindPermission(kind=ToolKind.Edit, allowed=False))


def test_edit_permission_matches_edit():
    p = EditPermission(allowed=True)
    assert p.matches(KindPermission(kind=ToolKind.Edit, allowed=False))
    assert not p.matches(KindPermission(kind=ToolKind.Read, allowed=False))


def test_execute_permission_matches_execute():
    p = ExecutePermission(allowed=True)
    assert p.matches(KindPermission(kind=ToolKind.Execute, allowed=False))
    assert not p.matches(KindPermission(kind=ToolKind.Read, allowed=False))


def test_execute_permission_command_glob():
    p = ExecutePermission(command="ls*", allowed=True)
    assert p.matches(ExecutePermission(command="ls -la", allowed=False))
    assert not p.matches(ExecutePermission(command="rm -rf /", allowed=False))


def test_execute_permission_command_pattern_requires_command_on_request():
    """A command-specific policy shouldn't match a request without a command."""
    p = ExecutePermission(command="ls*", allowed=False)
    assert not p.matches(KindPermission(kind=ToolKind.Execute, allowed=False))
    assert not p.matches(ExecutePermission(command="", allowed=False))


def test_execute_permission_no_command_matches_all_executes():
    """ExecutePermission without command pattern matches any execute."""
    p = ExecutePermission(allowed=True)
    assert p.matches(ExecutePermission(command="rm -rf /", allowed=False))
    assert p.matches(KindPermission(kind=ToolKind.Execute, allowed=False))


def test_path_permission_glob_match():
    p = PathPermission(path="/scratch/**", kind=ToolKind.Read, allowed=True)
    assert p.matches(
        PathPermission(path="/scratch/task1/file.txt", kind=ToolKind.Read, allowed=False)
    )
    assert not p.matches(PathPermission(path="/other/file.txt", kind=ToolKind.Read, allowed=False))


def test_path_permission_wrong_kind():
    p = PathPermission(path="/scratch/**", kind=ToolKind.Read, allowed=True)
    assert not p.matches(
        PathPermission(path="/scratch/file.txt", kind=ToolKind.Edit, allowed=False)
    )


def test_path_permission_only_matches_path_permissions():
    p = PathPermission(path="/scratch/**", kind=ToolKind.Read, allowed=True)
    assert not p.matches(KindPermission(kind=ToolKind.Read, allowed=False))


def test_permissions_test_returns_none_when_empty():
    perms = Permissions()
    assert perms.test(KindPermission(kind=ToolKind.Read, allowed=False)) is None


def test_permissions_test_last_matching_wins():
    perms = Permissions(
        permissions=[
            KindPermission(kind=ToolKind.Read, allowed=True),
            KindPermission(kind=ToolKind.Read, allowed=False),
        ]
    )
    assert perms.test(KindPermission(kind=ToolKind.Read, allowed=False)) is False


def test_permissions_test_non_matching_skipped():
    perms = Permissions(
        permissions=[
            KindPermission(kind=ToolKind.Execute, allowed=False),
            KindPermission(kind=ToolKind.Read, allowed=True),
        ]
    )
    assert perms.test(KindPermission(kind=ToolKind.Read, allowed=False)) is True
    assert perms.test(KindPermission(kind=ToolKind.Execute, allowed=False)) is False
    assert perms.test(KindPermission(kind=ToolKind.Fetch, allowed=False)) is None


def test_kind_permission_covers_path_permission():
    """A broad KindPermission policy should match a specific PathPermission request."""
    perms = Permissions(permissions=[KindPermission(kind=ToolKind.Read, allowed=True)])
    assert (
        perms.test(PathPermission(path="/scratch/file.txt", kind=ToolKind.Read, allowed=False))
        is True
    )


def test_path_deny_overrides_kind_allow():
    """Path-specific deny overrides broad kind allow via last-match-wins."""
    perms = Permissions(
        permissions=[
            KindPermission(kind=ToolKind.Read, allowed=True),
            PathPermission(path="/secret/**", kind=ToolKind.Read, allowed=False),
        ]
    )
    # Reading a secret file — path deny wins
    req = PathPermission(path="/secret/key.pem", kind=ToolKind.Read, allowed=False)
    assert perms.test(req) is False
    # Reading a non-secret file — path deny doesn't match, kind allow wins
    req = PathPermission(path="/public/readme.md", kind=ToolKind.Read, allowed=False)
    assert perms.test(req) is True


def test_path_permission_approval_scoped_to_kind():
    """Approving a PathPermission for read should NOT cover edit at the same path."""
    perms = Permissions(
        permissions=[PathPermission(path="/scratch/**", kind=ToolKind.Read, allowed=True)]
    )
    assert (
        perms.test(PathPermission(path="/scratch/f.txt", kind=ToolKind.Read, allowed=False)) is True
    )
    assert (
        perms.test(PathPermission(path="/scratch/f.txt", kind=ToolKind.Edit, allowed=False)) is None
    )

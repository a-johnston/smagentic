from smagentic.permissions import (
    CommandRule,
    LabeledPermission,
    PathRule,
    Permission,
    Permissions,
    ToolKind,
    ToolKindRule,
)


def test_kind_rule_matches_exact_kind():
    r = ToolKindRule(kind=ToolKind.Read)
    assert r.matches(ToolKindRule(kind=ToolKind.Read))
    assert not r.matches(ToolKindRule(kind=ToolKind.Execute))


def test_path_rule_matches_glob():
    r = PathRule(path="/scratch/**")
    assert r.matches(PathRule(path="/scratch/task1/file.txt"))
    assert not r.matches(PathRule(path="/other/file.txt"))


def test_path_rule_only_matches_path_rules():
    r = PathRule(path="/scratch/**")
    assert not r.matches(ToolKindRule(kind=ToolKind.Read))


def test_command_rule_matches_fnmatch():
    r = CommandRule(command="ls*")
    assert r.matches(CommandRule(command="ls -la"))
    assert not r.matches(CommandRule(command="rm -rf /"))


def test_permission_matches_same_rules():
    p1 = Permission.from_rules(ToolKindRule(kind=ToolKind.Read))
    p2 = Permission.from_rules(ToolKindRule(kind=ToolKind.Read))
    assert p1.matches(p2)


def test_permission_no_match_different_kind():
    p1 = Permission.from_rules(ToolKindRule(kind=ToolKind.Read))
    p2 = Permission.from_rules(ToolKindRule(kind=ToolKind.Edit))
    assert not p1.matches(p2)


def test_permission_matches_composite():
    """A composite permission with kind+path matches another with same kind+matching path."""
    policy = Permission.from_rules(ToolKindRule(kind=ToolKind.Read), PathRule(path="/scratch/**"))
    request = Permission.from_rules(
        ToolKindRule(kind=ToolKind.Read), PathRule(path="/scratch/file.txt")
    )
    assert policy.matches(request)


def test_permission_no_match_wrong_path():
    policy = Permission.from_rules(ToolKindRule(kind=ToolKind.Read), PathRule(path="/scratch/**"))
    request = Permission.from_rules(
        ToolKindRule(kind=ToolKind.Read), PathRule(path="/other/file.txt")
    )
    assert not policy.matches(request)


def test_permission_no_match_different_rule_count():
    """If one permission has more rules than can be matched, it doesn't match."""
    policy = Permission.from_rules(ToolKindRule(kind=ToolKind.Read))
    request = Permission.from_rules(ToolKindRule(kind=ToolKind.Read), PathRule(path="/foo"))
    assert not policy.matches(request)


def test_permission_composite_wrong_kind():
    """Path matches but kind doesn't — should not match."""
    policy = Permission.from_rules(ToolKindRule(kind=ToolKind.Read), PathRule(path="/scratch/**"))
    request = Permission.from_rules(
        ToolKindRule(kind=ToolKind.Edit), PathRule(path="/scratch/file.txt")
    )
    assert not policy.matches(request)


def test_labeled_permission_test_returns_allowed():
    lp = LabeledPermission(
        permission=Permission.from_rules(ToolKindRule(kind=ToolKind.Read)), allowed=True
    )
    assert lp.test(Permission.from_rules(ToolKindRule(kind=ToolKind.Read))) is True


def test_labeled_permission_test_returns_none_on_mismatch():
    lp = LabeledPermission(
        permission=Permission.from_rules(ToolKindRule(kind=ToolKind.Read)), allowed=True
    )
    assert lp.test(Permission.from_rules(ToolKindRule(kind=ToolKind.Edit))) is None


def test_permissions_test_returns_none_when_empty():
    perms = Permissions()
    assert perms.test(Permission.from_rules(ToolKindRule(kind=ToolKind.Read))) is None


def test_permissions_test_last_matching_wins():
    perms = Permissions(
        permissions=[
            LabeledPermission(
                permission=Permission.from_rules(ToolKindRule(kind=ToolKind.Read)), allowed=True
            ),
            LabeledPermission(
                permission=Permission.from_rules(ToolKindRule(kind=ToolKind.Read)), allowed=False
            ),
        ]
    )
    assert perms.test(Permission.from_rules(ToolKindRule(kind=ToolKind.Read))) is False


def test_permissions_test_non_matching_skipped():
    perms = Permissions(
        permissions=[
            LabeledPermission(
                permission=Permission.from_rules(ToolKindRule(kind=ToolKind.Execute)), allowed=False
            ),
            LabeledPermission(
                permission=Permission.from_rules(ToolKindRule(kind=ToolKind.Read)), allowed=True
            ),
        ]
    )
    assert perms.test(Permission.from_rules(ToolKindRule(kind=ToolKind.Read))) is True
    assert perms.test(Permission.from_rules(ToolKindRule(kind=ToolKind.Execute))) is False
    assert perms.test(Permission.from_rules(ToolKindRule(kind=ToolKind.Fetch))) is None


def test_path_deny_overrides_kind_allow():
    """Path-specific deny overrides broad kind allow via last-match-wins."""
    perms = Permissions(
        permissions=[
            LabeledPermission(
                permission=Permission.from_rules(ToolKindRule(kind=ToolKind.Read)), allowed=True
            ),
            LabeledPermission(
                permission=Permission.from_rules(
                    ToolKindRule(kind=ToolKind.Read), PathRule(path="/secret/**")
                ),
                allowed=False,
            ),
        ]
    )
    # Reading a secret file — path deny wins
    secret = Permission.from_rules(
        ToolKindRule(kind=ToolKind.Read), PathRule(path="/secret/key.pem")
    )
    assert perms.test(secret) is False
    # Reading a non-secret file — path deny doesn't match, kind allow wins
    public = Permission.from_rules(ToolKindRule(kind=ToolKind.Read))
    assert perms.test(public) is True

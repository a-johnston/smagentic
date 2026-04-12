from smagentic.permissions import (
    CommandRule,
    LabeledPermission,
    Permission,
    PermissionKind,
    PermissionKindRule,
    Permissions,
)
from smagentic.task import PendingTaskStep, Task


def _make_task() -> Task[PendingTaskStep]:
    return Task.create("wf", "msg").map_step(lambda s: s.next_step("s"))


def test_task_role_permissions_default():
    task = _make_task()
    assert task.role_permissions == {}


def test_task_role_permissions_persist():
    task = _make_task()
    perms = Permissions(
        permissions=[
            LabeledPermission(
                permission=Permission.from_rules(PermissionKindRule(kind=PermissionKind.Read)),
                allowed=True,
            )
        ]
    )
    task.role_permissions["default"] = perms
    assert task.role_permissions["default"].permissions[0].allowed is True


def test_role_permissions_fresh_after_with_step():
    """role_permissions are shared on the Task, not the step."""
    task = _make_task()
    task.role_permissions["agent"] = Permissions(
        permissions=[Permission.from_rules(CommandRule(command="ls")).label(allowed=True)]
    )
    finalized = task.step.finalize("done")
    next_task = task.with_step(finalized.next_step("s2"))
    # with_step preserves role_permissions since they're on the Task
    assert "agent" in next_task.role_permissions
    assert next_task.role_permissions == task.role_permissions

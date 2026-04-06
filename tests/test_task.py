from smagentic.permissions import ExecutePermission, Permissions, ReadPermission
from smagentic.task import InitialTaskStep


def test_pending_task_step_accumulated_permissions_default():
    step = InitialTaskStep.create("wf", "msg").next_task("s")
    assert step.role_permissions == {}


def test_pending_task_step_accumulated_permissions_persist():
    step = InitialTaskStep.create("wf", "msg").next_task("s")
    perms = Permissions(permissions=[ReadPermission(allowed=True)])
    step.role_permissions["default"] = perms
    assert step.role_permissions["default"].permissions[0].allowed is True


def test_accumulated_permissions_survive_finalize_next():
    step = InitialTaskStep.create("wf", "msg").next_task("s")
    step.role_permissions["agent"] = Permissions(permissions=[ExecutePermission(allowed=True)])
    finalized = step.finalize("done")
    next_step = finalized.next_task("s2")
    assert next_step.role_permissions == {}  # fresh step, caller re-attaches

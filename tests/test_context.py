import pytest

from smagentic.context import (
    AppContext,
    TaskContext,
    display_path,
    get_task_context,
    resolve_path,
    use_app_context,
    use_task_context,
)
from smagentic.task import Task


def _make_task():
    return Task.create("test", "msg").map_step(lambda s: s.next_step("state"))


def test_get_task_context_raises_outside_task():
    use_task_context(None)
    with pytest.raises(RuntimeError, match="No active smagentic task context"):
        get_task_context()


def test_get_task_context_returns_context():
    task = _make_task()
    ctx = TaskContext(task=task, role="worker")
    use_task_context(ctx)
    try:
        assert get_task_context() is ctx
    finally:
        use_task_context(None)


def test_task_context_fields():
    task = _make_task()
    ctx = TaskContext(task=task, role="agent")
    use_task_context(ctx)
    try:
        retrieved = get_task_context()
        assert retrieved.task is task
        assert retrieved.role == "agent"
    finally:
        use_task_context(None)


def test_resolve_path_absolute():
    assert resolve_path("/tmp/foo.txt") == "/tmp/foo.txt"


def test_resolve_path_scratch():
    task = _make_task()
    app_ctx = AppContext.create()
    with use_app_context(app_ctx):
        use_task_context(TaskContext(task=task, role="test"))
        try:
            resolved = resolve_path("scratch://foo/bar.txt")
            scratch = str(app_ctx.scratch_root.expanduser() / task.task_id)
            assert resolved == f"{scratch}/foo/bar.txt"
        finally:
            use_task_context(None)


def test_resolve_path_scratch_parent_clamped():
    task = _make_task()
    app_ctx = AppContext.create()
    with use_app_context(app_ctx):
        use_task_context(TaskContext(task=task, role="test"))
        try:
            resolved = resolve_path("scratch://../../etc/passwd")
            scratch = str((app_ctx.scratch_root.expanduser() / task.task_id).resolve())
            assert resolved == scratch
        finally:
            use_task_context(None)


def test_resolve_path_relative_rejected():
    use_task_context(None)
    with pytest.raises(ValueError, match="Relative path"):
        resolve_path("foo/bar.txt")


def test_resolve_path_scratch_no_context():
    use_task_context(None)
    with pytest.raises(ValueError, match="no active task context"):
        resolve_path("scratch://foo.txt")


def test_display_path_under_prefix():
    assert display_path("/scratch/abc/foo.txt", "/scratch/abc/") == "scratch://foo.txt"


def test_display_path_not_under_prefix():
    assert display_path("/other/foo.txt", "/scratch/abc/") == "/other/foo.txt"


def test_display_path_empty_prefix():
    assert display_path("/any/path.txt", "") == "/any/path.txt"


def test_display_path_scratch_scheme_passthrough():
    assert display_path("scratch://foo.txt", "/scratch/abc/") == "scratch://foo.txt"

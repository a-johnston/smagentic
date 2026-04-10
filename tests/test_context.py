import pytest

from smagentic.context import (
    TaskContext,
    get_task_context,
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

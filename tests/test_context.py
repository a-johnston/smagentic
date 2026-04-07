import pytest

from smagentic.context import (
    TaskContext,
    get_task_context,
    use_task_context,
)
from smagentic.task import InitialTaskStep


def _make_task():
    return InitialTaskStep.create("test", "msg").next_task("state")


def test_get_task_context_raises_outside_task():
    with (
        use_task_context(None),
        pytest.raises(RuntimeError, match="No active smagentic task context"),
    ):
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

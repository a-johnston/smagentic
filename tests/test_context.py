"""Tests for smagentic.context module."""

from pathlib import Path

import pytest

from smagentic.context import (
    FileAccess,
    TaskContext,
    get_task_context,
    use_task_context,
)


def test_get_task_context_raises_outside_task():
    with (
        use_task_context(None),
        pytest.raises(RuntimeError, match="No active smagentic task context"),
    ):
        get_task_context()


def test_get_task_context_returns_context(tmp_path: Path):
    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.NONE)
    with use_task_context(ctx):
        assert get_task_context() == ctx


def test_get_scratch_dir(tmp_path: Path):
    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.NONE)
    with use_task_context(ctx):
        assert get_task_context().scratch_dir == tmp_path


def test_none_access(tmp_path: Path):
    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.NONE)
    with use_task_context(ctx):
        assert not get_task_context().can_read()
        assert not get_task_context().can_write()


def test_read_access(tmp_path: Path):
    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.READ)
    with use_task_context(ctx):
        assert get_task_context().can_read()
        assert not get_task_context().can_write()


def test_read_write_access(tmp_path: Path):
    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.READ_WRITE)
    with use_task_context(ctx):
        assert get_task_context().can_read()
        assert get_task_context().can_write()

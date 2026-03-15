"""Tests for smagentic.context module."""

from pathlib import Path

import pytest

from smagentic.context import (
    FileAccess,
    TaskContext,
    check_read,
    check_write,
    get_scratch_dir,
    get_task_context,
)


def test_get_task_context_raises_outside_task():
    """get_task_context raises RuntimeError when no context is set."""
    from smagentic.context import _current

    token = _current.set(None)
    try:
        with pytest.raises(RuntimeError, match="No active smagentic task context"):
            get_task_context()
    finally:
        _current.reset(token)


def test_get_task_context_returns_context(tmp_path: Path):
    """get_task_context returns the context set by _set_context."""
    from smagentic.context import _current, _set_context

    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.NONE)
    token = _set_context(ctx)
    try:
        result = get_task_context()
        assert result is ctx
        assert result.task_id == "test"
    finally:
        _current.reset(token)


def test_get_scratch_dir(tmp_path: Path):
    """get_scratch_dir returns the scratch directory from the context."""
    from smagentic.context import _current, _set_context

    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.NONE)
    token = _set_context(ctx)
    try:
        assert get_scratch_dir() == tmp_path
    finally:
        _current.reset(token)


def test_check_read_raises_with_none_access(tmp_path: Path):
    """check_read raises PermissionError when file_access is NONE."""
    from smagentic.context import _current, _set_context

    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.NONE)
    token = _set_context(ctx)
    try:
        with pytest.raises(PermissionError):
            check_read()
    finally:
        _current.reset(token)


def test_check_read_passes_with_read_access(tmp_path: Path):
    """check_read does not raise when file_access is READ."""
    from smagentic.context import _current, _set_context

    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.READ)
    token = _set_context(ctx)
    try:
        check_read()  # should not raise
    finally:
        _current.reset(token)


def test_check_write_raises_without_write_access(tmp_path: Path):
    """check_write raises PermissionError when file_access is not READ_WRITE."""
    from smagentic.context import _current, _set_context

    for access in (FileAccess.NONE, FileAccess.READ):
        ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=access)
        token = _set_context(ctx)
        try:
            with pytest.raises(PermissionError):
                check_write()
        finally:
            _current.reset(token)


def test_check_write_passes_with_read_write_access(tmp_path: Path):
    """check_write does not raise when file_access is READ_WRITE."""
    from smagentic.context import _current, _set_context

    ctx = TaskContext(task_id="test", scratch_dir=tmp_path, file_access=FileAccess.READ_WRITE)
    token = _set_context(ctx)
    try:
        check_write()  # should not raise
    finally:
        _current.reset(token)


def test_set_context_returns_resettable_token(tmp_path: Path):
    """_set_context returns a token; _current.reset(token) clears the context."""
    from smagentic.context import _current, _set_context
    ctx = TaskContext(task_id="t", scratch_dir=tmp_path, file_access=FileAccess.NONE)
    token = _set_context(ctx)
    assert get_task_context().task_id == "t"
    _current.reset(token)
    # After reset, context should be None again
    with pytest.raises(RuntimeError):
        get_task_context()

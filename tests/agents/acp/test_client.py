import asyncio
import sys
from unittest.mock import AsyncMock

import pytest
from acp.schema import EnvVariable

from smagentic.agents.acp.client import AcpClient
from smagentic.tool import ToolPermissionException


@pytest.fixture
def client():
    c = AcpClient()
    setattr(c, "_request", AsyncMock())  # noqa: B010
    return c


async def test_create_terminal_and_read_output(client):
    resp = await client.create_terminal(
        command=sys.executable, session_id="s1", args=["-c", "print('hello world')"]
    )
    terminal_id = resp.terminal_id

    await client.wait_for_terminal_exit(session_id="s1", terminal_id=terminal_id)
    output_resp = await client.terminal_output(session_id="s1", terminal_id=terminal_id)

    assert "hello world" in output_resp.output
    assert output_resp.truncated is False
    assert output_resp.exit_status is not None
    assert output_resp.exit_status.exit_code == 0

    await client.release_terminal(session_id="s1", terminal_id=terminal_id)
    assert terminal_id not in client._terminals


async def test_terminal_exit_code_nonzero(client):
    resp = await client.create_terminal(
        command=sys.executable, session_id="s1", args=["-c", "raise SystemExit(42)"]
    )
    exit_resp = await client.wait_for_terminal_exit(session_id="s1", terminal_id=resp.terminal_id)
    assert exit_resp.exit_code == 42
    await client.release_terminal(session_id="s1", terminal_id=resp.terminal_id)


async def test_kill_terminal(client):
    resp = await client.create_terminal(
        command=sys.executable,
        session_id="s1",
        args=["-c", "import time; time.sleep(60)"],
    )
    await asyncio.sleep(0.1)

    await client.kill_terminal(session_id="s1", terminal_id=resp.terminal_id)
    exit_resp = await client.wait_for_terminal_exit(session_id="s1", terminal_id=resp.terminal_id)

    assert exit_resp.signal is not None or exit_resp.exit_code is not None
    await client.release_terminal(session_id="s1", terminal_id=resp.terminal_id)


async def test_terminal_with_env(client):
    resp = await client.create_terminal(
        command=sys.executable,
        session_id="s1",
        args=["-c", "import os; print(os.environ['TEST_VAR_XYZ'])"],
        env=[EnvVariable(name="TEST_VAR_XYZ", value="custom_value")],
    )
    await client.wait_for_terminal_exit(session_id="s1", terminal_id=resp.terminal_id)
    output_resp = await client.terminal_output(session_id="s1", terminal_id=resp.terminal_id)
    assert "custom_value" in output_resp.output
    await client.release_terminal(session_id="s1", terminal_id=resp.terminal_id)


async def test_terminal_with_cwd(client, tmp_path):
    resp = await client.create_terminal(
        command=sys.executable,
        session_id="s1",
        args=["-c", "import os; print(os.getcwd())"],
        cwd=str(tmp_path),
    )
    await client.wait_for_terminal_exit(session_id="s1", terminal_id=resp.terminal_id)
    output_resp = await client.terminal_output(session_id="s1", terminal_id=resp.terminal_id)
    assert str(tmp_path) in output_resp.output
    await client.release_terminal(session_id="s1", terminal_id=resp.terminal_id)


async def test_terminal_output_byte_limit(client):
    resp = await client.create_terminal(
        command=sys.executable,
        session_id="s1",
        args=["-c", "print('x' * 1000)"],
        output_byte_limit=100,
    )
    await client.wait_for_terminal_exit(session_id="s1", terminal_id=resp.terminal_id)
    output_resp = await client.terminal_output(session_id="s1", terminal_id=resp.terminal_id)
    assert output_resp.truncated is True
    assert len(output_resp.output.encode()) <= 100
    await client.release_terminal(session_id="s1", terminal_id=resp.terminal_id)


async def test_read_text_file(client, tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("line1\nline2\nline3\n")

    resp = await client.read_text_file(path=str(f), session_id="s1")
    assert resp.content == "line1\nline2\nline3\n"


async def test_read_text_file_with_limit(client, tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("line1\nline2\nline3\n")

    resp = await client.read_text_file(path=str(f), session_id="s1", limit=2)
    assert resp.content == "line1\nline2\n"


async def test_read_text_file_with_line_and_limit(client, tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("line1\nline2\nline3\nline4\n")

    resp = await client.read_text_file(path=str(f), session_id="s1", line=2, limit=2)
    assert resp.content == "line2\nline3\n"


async def test_write_text_file(client, tmp_path):
    f = tmp_path / "output.txt"

    resp = await client.write_text_file(content="hello", path=str(f), session_id="s1")
    assert resp is not None
    assert f.read_text() == "hello"


async def test_write_text_file_creates_parents(client, tmp_path):
    f = tmp_path / "a" / "b" / "c.txt"

    await client.write_text_file(content="nested", path=str(f), session_id="s1")
    assert f.read_text() == "nested"


async def test_terminal_stderr_merged_to_stdout(client):
    resp = await client.create_terminal(
        command=sys.executable,
        session_id="s1",
        args=["-c", "import sys; sys.stderr.write('err_output\\n')"],
    )
    await client.wait_for_terminal_exit(session_id="s1", terminal_id=resp.terminal_id)
    output_resp = await client.terminal_output(session_id="s1", terminal_id=resp.terminal_id)
    assert "err_output" in output_resp.output
    await client.release_terminal(session_id="s1", terminal_id=resp.terminal_id)


async def test_create_terminal_requests_execute_permission(client):
    await client.create_terminal(command="echo", session_id="s1", args=["hello"])
    request = client._request.call_args[0][0]
    rules = request.permission.rules
    assert rules[0].kind.value == "execute"
    assert rules[1].command == "echo hello"
    # cleanup
    for t in list(client._terminals.values()):
        await t.cleanup()


async def test_read_text_file_requests_read_permission(client, tmp_path):
    f = tmp_path / "test.txt"
    f.write_text("content")

    await client.read_text_file(path=str(f), session_id="s1")
    request = client._request.call_args[0][0]
    rules = request.permission.rules
    assert rules[0].kind.value == "read"
    assert rules[1].path == str(f)


async def test_write_text_file_requests_edit_permission(client, tmp_path):
    f = tmp_path / "test.txt"

    await client.write_text_file(content="hi", path=str(f), session_id="s1")
    request = client._request.call_args[0][0]
    rules = request.permission.rules
    assert rules[0].kind.value == "edit"
    assert rules[1].path == str(f)


async def test_permission_denied_raises(tmp_path):
    client = AcpClient()
    setattr(client, "_request", AsyncMock(side_effect=ToolPermissionException()))  # noqa: B010

    with pytest.raises(ToolPermissionException):
        await client.read_text_file(path=str(tmp_path / "x"), session_id="s1")

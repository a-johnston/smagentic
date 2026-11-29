import sys
import time
from pathlib import Path

import pytest

from smagentic.acp import AcpSession, AcpSessionError, ConfigOptionError
from smagentic.tools import Tool, ToolServer
from tests.fakes.environment import FAKE_AGENT
from tests.fakes.scripts import events, write_script

TOKEN = "tok"


@pytest.fixture
async def tools():
    server = ToolServer("127.0.0.1", TOKEN)
    await server.start()

    def finish(message: str) -> str:
        return f"finished: {message}"

    server.set_tools([Tool.from_function(finish, exits=True)])
    yield server
    await server.close()


async def _open(script: Path, tools: ToolServer, cwd: Path, **kwargs) -> AcpSession:
    kwargs.setdefault("model", None)
    kwargs.setdefault("effort", None)
    return await AcpSession.open(
        [sys.executable, str(FAKE_AGENT), str(script)],
        cwd=str(cwd),
        mcp_url=tools.url("127.0.0.1"),
        token=TOKEN,
        **kwargs,
    )


async def test_session_setup_and_prompt(tmp_path, tools):
    script = write_script(tmp_path / "s.json", [[{"say": "hello "}, {"say": "world"}]])
    session = await _open(script, tools, tmp_path, model="m2", effort="high")
    try:
        assert await session.prompt("do it") == "hello world"
    finally:
        await session.close()

    (init,) = events(script, "initialize")
    capabilities = init["client_capabilities"] or {}
    assert not any(capabilities.get("fs", {}).values())
    assert not capabilities.get("terminal")
    assert init["client_info"] == "smagentic"
    (new,) = events(script, "new_session")
    assert new["cwd"] == str(tmp_path)
    (server,) = new["mcp_servers"]
    assert server["url"] == tools.url("127.0.0.1")
    assert server["headers"] == [{"name": "Authorization", "value": f"Bearer {TOKEN}"}]
    assert [e["mode"] for e in events(script, "set_mode")] == ["bypassPermissions"]
    assert {e["config_id"]: e["value"] for e in events(script, "set_config")} == {
        "model": "m2",
        "thought_level": "high",
    }
    assert [e["text"] for e in events(script, "prompt")] == ["do it"]


async def test_model_matched_by_display_name(tmp_path, tools):
    script = write_script(tmp_path / "s.json", [])
    session = await _open(script, tools, tmp_path, model="Model M1")
    await session.close()
    assert [e["value"] for e in events(script, "set_config")] == ["m1"]


async def test_unknown_effort_fails_listing_values(tmp_path, tools):
    script = write_script(tmp_path / "s.json", [])
    with pytest.raises(
        ConfigOptionError, match="thought_level 'max' not offered; available: low, high"
    ):
        await _open(script, tools, tmp_path, effort="max")


async def test_agent_exit_mid_turn_raises_promptly(tmp_path, tools):
    script = write_script(tmp_path / "s.json", [[{"say": "bye"}, {"exit": 1}]])
    session = await _open(script, tools, tmp_path)
    started = time.monotonic()
    try:
        with pytest.raises(AcpSessionError, match="exited with code 1"):
            await session.prompt("go")
    finally:
        await session.close()
    assert time.monotonic() - started < 5
    assert not session.alive


async def test_tool_call_with_session_token(tmp_path, tools):
    script = write_script(tmp_path / "s.json", [[{"call": "finish", "args": {"message": "ok"}}]])
    session = await _open(script, tools, tmp_path)
    try:
        await session.prompt("go")
    finally:
        await session.close()
    (call,) = events(script, "call")
    assert not call["is_error"]
    assert call["text"] == "finished: ok"
    assert [e.name for e in tools.take_exits()] == ["finish"]


async def test_tool_call_with_bad_token_fails(tmp_path, tools):
    script = write_script(
        tmp_path / "s.json", [[{"call": "finish", "args": {"message": "x"}, "token": "wrong"}]]
    )
    session = await _open(script, tools, tmp_path)
    try:
        await session.prompt("go")
    finally:
        await session.close()
    (call,) = events(script, "call")
    assert call["is_error"]
    assert "error" in call["text"].lower()
    assert tools.take_exits() == []


async def test_permission_requests_are_allowed(tmp_path, tools):
    script = write_script(tmp_path / "s.json", [[{"permission": "run rm"}]])
    session = await _open(script, tools, tmp_path)
    try:
        await session.prompt("go")
    finally:
        await session.close()
    (permission,) = events(script, "permission")
    assert permission["outcome"] == {"outcome": "selected", "optionId": "yes"}


async def test_auth_status_is_handled_not_logged_as_an_error(tmp_path, tools, caplog):
    script = write_script(tmp_path / "s.json", [[{"auth": "unauthenticated"}, {"say": "ok"}]])
    session = await _open(script, tools, tmp_path)
    try:
        assert session.auth_state == "authenticated"
        assert await session.prompt("go") == "ok"
        assert session.auth_state == "unauthenticated"
    finally:
        await session.close()
    assert not [r for r in caplog.records if r.levelname == "ERROR"]
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any("unauthenticated" in w for w in warnings)
    assert not any("Fake Pro" in r.getMessage() for r in caplog.records)

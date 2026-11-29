"""A scripted ACP agent for tests: `acp_agent.py <script.json>`.

The script is a JSON list of turns, one per prompt; each turn is a list of actions:

- {"say": text}: send an agent_message_chunk
- {"call": tool, "args": {...}, "token": optional override}: call a tool on the MCP server given
  in session/new's mcpServers, using its URL and headers (or the overridden bearer token). As
  with real harnesses, the tool list is read once at session/new, and a tool that wasn't listed
  then can't be called (the call is logged as an error). The
  string "$START" in args (or in a shell command) is replaced with the branch named under the
  latest prompt's "## Start from" heading.
- {"shell": cmd}: run a shell command in the session's cwd
- {"permission": title}: ask the client for permission
- {"auth": state}: send claude-agent-acp's `auth/status_update` notification (also sent with
  "authenticated" at session/new)
- {"sleep": seconds}: wait, as a long turn would
- {"exit": code}: exit the process immediately

A prompt past the end of the script runs an empty turn. Turns are counted across processes using
the log, so a restarted agent carries on with the next turn.

Everything received is appended to `<script>.log.json` as a list of events.
"""

import asyncio
import contextlib
import json
import os
import re
import subprocess
import sys
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any, cast

from acp import PROTOCOL_VERSION, Agent, RequestError, run_agent
from acp.schema import (
    AgentCapabilities,
    AgentMessageChunk,
    HttpMcpServer,
    InitializeResponse,
    McpCapabilities,
    NewSessionResponse,
    PermissionOption,
    PromptResponse,
    SessionConfigOptionSelect,
    SessionConfigSelectOption,
    SessionMode,
    SessionModeState,
    SetSessionConfigOptionResponse,
    SetSessionModeResponse,
    TextContentBlock,
    ToolCallUpdate,
)

MODES = ["default", "bypassPermissions"]
OPTIONS = {
    "model": ("Model", "model", ["m1", "m2"]),
    "thought_level": ("Thinking", "thought_level", ["low", "high"]),
}


class Log:
    def __init__(self, path: Path) -> None:
        self.path = path

    def read(self) -> list[dict[str, Any]]:
        return json.loads(self.path.read_text()) if self.path.exists() else []

    def add(self, event: str, **data: Any) -> None:
        events = self.read()
        events.append({"event": event, "pid": os.getpid(), **data})
        self.path.write_text(json.dumps(events, indent=1))


class Session:
    def __init__(self, cwd: str, mcp_servers: list[Any]) -> None:
        self.cwd = cwd
        self.mcp_servers = mcp_servers
        self.mode = MODES[0]
        self.config = {key: values[0] for key, (_, _, values) in OPTIONS.items()}
        self.start = ""
        self.tools: list[str] = []

    def config_options(self) -> list[SessionConfigOptionSelect]:
        return [
            SessionConfigOptionSelect(
                id=key,
                name=name,
                category=category,
                type="select",
                current_value=self.config[key],
                options=[
                    SessionConfigSelectOption(value=v, name=f"{name} {v.upper()}") for v in values
                ],
            )
            for key, (name, category, values) in OPTIONS.items()
        ]


class ScriptedAgent:
    def __init__(self, script: Path) -> None:
        self.turns: list[list[dict[str, Any]]] = json.loads(script.read_text())
        self.log = Log(script.with_name(script.name + ".log.json"))
        self.sessions: dict[str, Session] = {}
        self.conn: Any = None

    def on_connect(self, conn: Any) -> None:
        self.conn = conn

    async def initialize(
        self, protocol_version: int, client_capabilities=None, client_info=None, **_
    ):
        self.log.add(
            "initialize",
            protocol_version=protocol_version,
            client_capabilities=client_capabilities.model_dump(by_alias=True, exclude_none=True)
            if client_capabilities
            else None,
            client_info=client_info.name if client_info else None,
        )
        return InitializeResponse(
            protocol_version=PROTOCOL_VERSION,
            agent_capabilities=AgentCapabilities(mcp_capabilities=McpCapabilities(http=True)),
        )

    async def new_session(self, cwd: str, mcp_servers=None, **_):
        session_id = f"session-{len(self.sessions) + 1}"
        session = self.sessions[session_id] = Session(cwd, list(mcp_servers or []))
        # Like Claude Code and Pi: the MCP tool list is read once, when the session starts.
        session.tools = await self._list_tools(session)
        self.log.add(
            "new_session",
            session_id=session_id,
            cwd=cwd,
            mcp_servers=[
                s.model_dump(by_alias=True, exclude_none=True) for s in session.mcp_servers
            ],
            tools=session.tools,
        )
        await self._auth_status("authenticated")
        return NewSessionResponse(
            session_id=session_id,
            modes=SessionModeState(
                current_mode_id=session.mode,
                available_modes=[SessionMode(id=m, name=m) for m in MODES],
            ),
            config_options=session.config_options(),
        )

    async def set_session_mode(self, session_id: str, mode_id: str, **_):
        if mode_id not in MODES:
            raise RequestError.invalid_params({"mode_id": mode_id})
        self.sessions[session_id].mode = mode_id
        self.log.add("set_mode", session_id=session_id, mode=mode_id)
        return SetSessionModeResponse()

    async def set_config_option(self, config_id: str, session_id: str, value, **_):
        session = self.sessions[session_id]
        if config_id not in OPTIONS or value not in OPTIONS[config_id][2]:
            raise RequestError.invalid_params({"config_id": config_id, "value": value})
        session.config[config_id] = value
        self.log.add("set_config", session_id=session_id, config_id=config_id, value=value)
        return SetSessionConfigOptionResponse(config_options=session.config_options())

    async def prompt(self, session_id: str, prompt: list[Any], **_):
        text = "".join(getattr(block, "text", "") for block in prompt)
        turn_index = sum(1 for e in self.log.read() if e["event"] == "prompt")
        self.log.add("prompt", session_id=session_id, text=text, turn=turn_index)
        turn = self.turns[turn_index] if turn_index < len(self.turns) else []
        session = self.sessions[session_id]
        if found := re.search(r"^## Start from\n\n`([^`]+)`", text, re.MULTILINE):
            session.start = found.group(1)
        for action in turn:
            await self._run(session_id, session, action)
        return PromptResponse(stop_reason="end_turn")

    async def _run(self, session_id: str, session: Session, action: dict[str, Any]) -> None:
        action = json.loads(json.dumps(action).replace("$START", session.start))
        if "say" in action:
            await self.conn.session_update(
                session_id,
                AgentMessageChunk(
                    session_update="agent_message_chunk",
                    content=TextContentBlock(type="text", text=action["say"]),
                ),
            )
        elif "call" in action:
            await self._call(session, action["call"], action.get("args", {}), action.get("token"))
        elif "shell" in action:
            result = subprocess.run(
                action["shell"], shell=True, cwd=session.cwd, capture_output=True, text=True
            )
            self.log.add(
                "shell",
                cmd=action["shell"],
                code=result.returncode,
                output=(result.stdout + result.stderr)[-2000:],
            )
        elif "permission" in action:
            response = await self.conn.request_permission(
                session_id,
                ToolCallUpdate(tool_call_id="perm-1", title=action["permission"]),
                [
                    PermissionOption(option_id="no", name="Reject", kind="reject_once"),
                    PermissionOption(option_id="yes", name="Allow", kind="allow_once"),
                ],
            )
            self.log.add(
                "permission", outcome=response.outcome.model_dump(by_alias=True, exclude_none=True)
            )
        elif "auth" in action:
            await self._auth_status(action["auth"])
        elif "sleep" in action:
            await asyncio.sleep(float(action["sleep"]))
        elif "exit" in action:
            sys.stdout.flush()
            os._exit(int(action["exit"]))
        else:
            raise ValueError(f"unknown action {action}")

    async def _auth_status(self, state: str) -> None:
        # Not part of the ACP schema: claude-agent-acp sends it unprompted at session start.
        await self.conn._conn.send_notification(
            "auth/status_update",
            {"state": state, "accounts": [{"label": "Fake Pro", "active": True}]},
        )

    async def _list_tools(self, session: Session) -> list[str]:
        server = next((s for s in session.mcp_servers if isinstance(s, HttpMcpServer)), None)
        if server is None:
            return []
        try:
            async with _mcp_client(server, None) as client:
                return [tool.name for tool in (await client.list_tools()).tools]
        except Exception as exc:
            self.log.add("list_tools", error=_describe(exc))
            return []

    async def _call(self, session: Session, tool: str, args: dict, token: str | None) -> None:
        if tool not in session.tools:
            text = f"no tool {tool!r} in this session; tools: {session.tools}"
            self.log.add("call", tool=tool, args=args, is_error=True, text=text)
            return
        server = next(s for s in session.mcp_servers if isinstance(s, HttpMcpServer))
        try:
            async with _mcp_client(server, token) as client:
                result = await client.call_tool(tool, args)
            text = "".join(getattr(c, "text", "") for c in result.content)
            self.log.add("call", tool=tool, args=args, is_error=result.is_error, text=text)
        except Exception as exc:
            self.log.add("call", tool=tool, args=args, is_error=True, text=_describe(exc))


@contextlib.asynccontextmanager
async def _mcp_client(server: HttpMcpServer, token: str | None) -> AsyncGenerator[Any]:
    # Imported here: the MCP client is slow to import and most scripts never use it.
    import httpx2
    from mcp.client import Client
    from mcp.client.streamable_http import streamable_http_client

    headers = {h.name: h.value for h in server.headers}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    async with (
        httpx2.AsyncClient(headers=headers) as http,
        Client(streamable_http_client(server.url, http_client=http)) as client,
    ):
        yield client


def _describe(exc: BaseException) -> str:
    if isinstance(exc, BaseExceptionGroup):
        return "; ".join(_describe(e) for e in exc.exceptions)
    return f"{type(exc).__name__}: {exc}"


async def main() -> None:
    await run_agent(cast(Agent, ScriptedAgent(Path(sys.argv[1]))))


if __name__ == "__main__":
    asyncio.run(main())

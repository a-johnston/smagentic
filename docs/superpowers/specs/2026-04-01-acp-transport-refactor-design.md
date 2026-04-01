# ACP Transport Refactor Design

**Date:** 2026-04-01
**Status:** Approved

## Background

The existing `AcpAgent` uses `acp-sdk` (BeeAI/LF Projects), an HTTP-based protocol unrelated to the
Zed Industries ACP protocol spoken by `claude-agent-acp` and the `agentclientprotocol` ecosystem.
The correct library is `agent-client-protocol` (agentclientprotocol/python-sdk), which implements
JSON-RPC over stdio — the stable, shipping transport. HTTP/WebSocket transport is on the ACP
roadmap but currently WIP; when added it will be in the same package.

This refactor replaces `acp-sdk` with `agent-client-protocol`, introduces a `Session` dataclass
for cross-agent session tracking, and introduces an `AcpTransport` abstraction so the HTTP
transport can slot in later without touching `AcpAgent`.

## Session

**`smagentic/session.py`** (new file):

```python
@dataclass
class Session:
    messages_sent_count: int = 0
    session_id: str | None = None
```

`messages_sent_count` tracks how many messages in the current `messages` list have already been
sent to the agent, so only new messages are included in the next call. `session_id` is an opaque
string set by the agent on first use (e.g. from `conn.new_session()`) and reused for subsequent
turns within the same workflow state execution.

`AgentState.execute()` creates `session = Session()` once at the top of the method and passes it
to every `agent.call()` in the loop. Each workflow state execution gets a fresh session. The same
`Session` object accumulates state across the multiple `call()` iterations within a single state
execution.

`Session` is generic — it is not ACP-specific. `CommonAgent` ignores both fields for now but is
expected to make use of them when message caching is added.

`Session` is exported from the top-level `smagentic` package.

## Agent.call() signature

`Agent.call()` gains a keyword-only `session` parameter:

```python
async def call(
    self, messages: list[Message], *extra_tools: Tool, session: Session | None = None
) -> tuple[AssistantMessage, list[ToolResult]]
```

`CommonAgent` ignores `session`. `AcpAgent` reads and mutates it. Callers that don't have a
session pass `None`.

## AcpTransport

**`smagentic/agents/transport.py`** (new file):

```python
class AcpTransport(MagicModel, abstract=True):
    async def run(self, input: str, session: Session) -> str: ...
    async def close(self) -> None: ...
```

`run()` is responsible for:

1. Lazy connection setup on first call
2. Creating a new protocol session if `session.session_id is None`, writing the returned ID back
   to `session.session_id`
3. Sending `input` as a prompt turn within the session
4. Returning the collected response text

`close()` tears down the connection and any subprocess.

### StdioAcpTransport

The only concrete implementation for now:

```python
class StdioAcpTransport(AcpTransport):
    command: list[str]
```

Uses `spawn_agent_process` from `agent-client-protocol` to launch the subprocess. Holds the
`ClientSideConnection` as private state. Implements the SDK's `Client` interface for callbacks:

- `session_update`: collects streamed response content
- `request_permission`: raises `NotImplementedError`
  - TODO: route to a new `PendingAction`-style type that surfaces the permission request to the
    workflow caller, analogous to how `PendingAction` surfaces user input prompts. Both would share
    a "prompt + options" shape. This will also be relevant for `CommonAgent` when tool permission
    is needed.

### Future HttpAcpTransport

When `agent-client-protocol` adds HTTP transport:

```python
class HttpAcpTransport(AcpTransport):
    url: str
```

No changes to `AcpAgent`, `Session`, or `AgentState` will be required.

## AcpAgent changes

`AcpAgent` loses:
- `url`, `command`, `startup_timeout`, `acp_agent_name` fields
- `_client`, `_session_client`, `_process`, `_messages_sent_count` private attrs
- `_wait_for_server()`, `_ensure_connected()` methods

`AcpAgent` gains:
- `transport: AcpTransport` field

`call()` uses `session.messages_sent_count` to slice `messages[session.messages_sent_count:]`
before formatting and passing to `transport.run()`. `AcpAgent` (not `AgentState`) owns the
increment — after each successful run it sets `session.messages_sent_count = len(messages)`.
On error it returns an error message without incrementing, so the next call retries the same
messages.

`close()` delegates to `transport.close()`.

The `acp_agent_name` field is removed because with `agent-client-protocol` the agent identity is
the process — the `command` on `StdioAcpTransport` captures it. There is no per-call agent name.

## AgentState changes

`execute()` creates a session at the top and passes it through:

```python
session = Session()
# ...
while True:
    response, transition_calls = await self.agent.call(messages, transition_tool, session=session)
```

The existing TODO comment about optionally fetching message history stays in place — the
`session_id` on `Session` is the hook point for future `(run_id, state_name) -> session`
caching.

## Dependency change

`pyproject.toml`: remove `acp-sdk`, add `agent-client-protocol`.

## Files changed

| File | Change |
|------|--------|
| `pyproject.toml` | swap `acp-sdk` → `agent-client-protocol` |
| `smagentic/session.py` | new — `Session` dataclass |
| `smagentic/agents/transport.py` | new — `AcpTransport`, `StdioAcpTransport` |
| `smagentic/agents/acp.py` | refactor — use `transport`, use `session` |
| `smagentic/agents/agent.py` | add `session` kwarg to `Agent.call()` and `CommonAgent.call()` |
| `smagentic/workflows/fsm/agent_state.py` | create and thread `Session` |
| `smagentic/__init__.py` | export `Session` |
| `tests/` | update ACP tests, add transport unit tests |

# AcpAgent Design

## Goal

Add `AcpAgent`, a new `Agent` subclass that delegates `call()` to an external process implementing the Agent Client Protocol (ACP) over stdio. The agent connects lazily, reuses a persistent session across calls, describes available tools as text in the system prompt, and parses the ACP response for tool invocations — returning the same `(AssistantMessage, list[ToolResult])` tuple as `CommonAgent` so the rest of the system is unchanged.

## Architecture

`AcpAgent` lives in `smagentic/acp_agent.py` alongside the existing `smagentic/agent.py`. It registers as a `NamedMagicModel` variant with `type="acp"` under the `Agent` discriminated union.

The `agent-client-protocol` Python library handles all ACP wire protocol details. `AcpAgent` wraps it with:

1. Lazy connection establishment on first `call()`
2. Session reuse across subsequent calls on the same instance
3. Tool description injection into the system prompt
4. Structured response parsing for tool invocations

No changes are needed to `AgentState`, `Workflow`, or any other smagentic component — `AcpAgent.call()` is a drop-in replacement for `CommonAgent.call()`.

## Class Fields

```python
class AcpAgent(Agent):
    command: list[str] | None = Field(default=None)
    url: str | None = Field(default=None)
    session_metadata: dict[str, Any] = Field(default_factory=dict)

    _client: Any | None = None
    _session_id: str | None = None
```

- At least one of `command` or `url` must be provided; validated in `model_post_init`.
- `url` takes priority: if set, connect to an existing ACP process. If connection fails and `command` is also set, fall back to spawning.
- If only `command` is set, always spawn.
- `session_metadata` is passed to `new_session` and can carry arbitrary key/value pairs to the ACP agent.
- `_client` and `_session_id` are private instance state, not part of the pydantic schema.

## Connection and Session Lifecycle

### `_ensure_connected()` (async)

Called at the start of every `call()`. Idempotent — no-op if already connected.

1. If `_session_id` is already set, return immediately.
2. If `url` is set, attempt to connect to the running process.
3. If `url` connection fails and `command` is set, spawn via `command`.
4. If only `command` is set, spawn directly.
5. Call `new_session(metadata=self.session_metadata)`, store the returned session ID in `_session_id`.

### Session persistence

One session per `AcpAgent` instance. Sessions are kept alive and reused across multiple `call()` invocations. This matches the ACP model where a session represents a stateful conversation with an agent.

### Error handling

- Connection failures raise a descriptive exception that `call()` catches and returns as an error `AssistantMessage` with `is_error=True`.
- If a mid-call error suggests the session is broken (network error, process exit), `_session_id` and `_client` are reset to `None` so the next `call()` reconnects.
- Subprocess management: if `AcpAgent` spawned the process itself, it is responsible for terminating it when the agent is garbage collected or explicitly closed. A `close()` async method handles graceful shutdown.

## Tool Description and Response Parsing

### Describing tools in the prompt

`call()` receives `*extra_tools: Tool` (typically just the `transition_tool` from `AgentState`). Before sending the prompt, a preamble is built:

```
You have the following tools available. To invoke a tool, respond with exactly one line:
TOOL_CALL: tool_name({"param": "value"})

Tools:
- transition(state: str) — transition the workflow to the named state
```

This preamble is appended to `self.system_prompt` and sent as the system message in the ACP `prompt` call.

### Parsing the response

After receiving the ACP response text:

1. Scan for a line matching `TOOL_CALL: name({...})`.
2. If found: parse the name and JSON args, construct a `ToolCall`, execute it against the tool map, and return `(AssistantMessage(content=response_text), [tool_result])`.
3. If not found: return `(AssistantMessage(content=response_text), [])`.

The `AssistantMessage` always contains the full response text regardless of whether a tool call was parsed from it.

### Format rationale

The `TOOL_CALL:` marker is simple, unambiguous, and model-agnostic. The ACP agent's underlying LLM will follow the instruction if it's clearly stated. Parsing is a single regex match — no complex extraction logic needed for the current use case (one tool, one call per turn).

## Dependencies

Add to `[project.dependencies]` in `pyproject.toml`:
```
agent-client-protocol>=0.1.0
```

Check `pip index versions agent-client-protocol` at implementation time to confirm the minimum available version. Use `>=` with whatever the current release is.

## Files

| Path | Change |
|------|--------|
| `smagentic/acp_agent.py` | New file — `AcpAgent` class |
| `smagentic/__init__.py` | Export `AcpAgent` |
| `pyproject.toml` | Add `agent-client-protocol` dependency |
| `tests/test_acp_agent.py` | New file — unit tests |

## Testing

Tests mock the ACP client at the `acp_agent` module boundary. Key cases:

- `_ensure_connected()` connects on first call, is a no-op on subsequent calls
- Connects to existing process when `url` is set
- Falls back to spawning when `url` unreachable and `command` is set
- Raises `ValueError` in `model_post_init` when neither `command` nor `url` provided
- `call()` with no tool call in response returns `(message, [])`
- `call()` with `TOOL_CALL:` in response returns `(message, [tool_result])`
- Broken session resets connection state so next call reconnects
- Malformed `TOOL_CALL:` line (bad JSON, unknown tool name) returns error `ToolResult`
- `close()` terminates a spawned subprocess; is a no-op when connected to an existing process via `url`

# Interactive ACP Permission Handling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `"prompt"` permission mode to `StdioAcpTransport` that pauses execution, surfaces permission requests to the workflow caller as `PermissionAction`, and resumes when the user responds.

**Architecture:** `request_permission` awaits an `asyncio.Future`. `transport.run()` wraps `conn.prompt()` in `asyncio.create_task` and uses `asyncio.wait` to detect pending permissions via an `asyncio.Event`. When detected, a `PermissionRequest` propagates up through `AcpAgent` (via exception) → `AgentState` → FSM → Runner → caller. The caller calls `action.resolve(option_id)` to fulfil the Future and re-submits the task to resume.

**Tech Stack:** Python 3.14, asyncio, Pydantic (MagicModel), agent-client-protocol SDK, pytest-asyncio

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `smagentic/agents/session.py` | Modify | Add `approved_permissions: set[str]` field |
| `smagentic/agents/acp/transport.py` | Modify | `PermissionRequest` dataclass, `"prompt"` mode, Future-based handling, `asyncio.wait` in `run()`, `resolve_permission()` |
| `smagentic/agents/acp/acp_agent.py` | Modify | `PermissionRequestSignal` exception, detect `PermissionRequest` from transport, `create_session()` override |
| `smagentic/agents/agent.py` | Modify | Add `create_session() -> Session` base method |
| `smagentic/actions.py` | Modify | `PermissionAction` with `resolve()` method |
| `smagentic/workflows/fsm/states.py` | Modify | Widen `execute()` return type to include `Action` |
| `smagentic/workflows/fsm/agent_state.py` | Modify | Catch `PermissionRequestSignal`, return `PermissionAction`, use `create_session()` |
| `smagentic/workflows/fsm/fsm.py` | Modify | Handle `Action` return from `execute()` in `process_step()` |
| `smagentic/__init__.py` | Modify | Export `PermissionAction` |
| `tests/test_session.py` | Modify | Test `approved_permissions` field |
| `tests/test_transport.py` | Modify | Tests for prompt mode, Future handling, resolve |
| `tests/test_acp_agent.py` | Create | Tests for `PermissionRequestSignal` propagation |
| `tests/test_fsm.py` | Modify | Tests for `PermissionAction` routing through FSM |

---

### Task 1: Session and PermissionRequest Data Types

**Files:**
- Modify: `smagentic/agents/session.py`
- Modify: `smagentic/agents/acp/transport.py`
- Modify: `tests/test_session.py`

- [ ] **Step 1: Write failing tests for Session.approved_permissions**

Add to `tests/test_session.py`:

```python
def test_session_approved_permissions_default():
    s = Session()
    assert s.approved_permissions == set()


def test_session_approved_permissions_mutable():
    s = Session()
    s.approved_permissions.add("perm-123")
    assert "perm-123" in s.approved_permissions
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_session.py -v`
Expected: FAIL — `Session` has no `approved_permissions` field

- [ ] **Step 3: Add approved_permissions to Session**

In `smagentic/agents/session.py`:

```python
from dataclasses import dataclass, field


@dataclass
class Session:
    messages_sent_count: int = 0
    session_id: str | None = None
    approved_permissions: set[str] = field(default_factory=set)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_session.py -v`
Expected: PASS

- [ ] **Step 5: Add PermissionRequest dataclass to transport.py**

Add after the `_PermissionHandler` type alias in `smagentic/agents/acp/transport.py`:

```python
from dataclasses import dataclass, field as dataclass_field


@dataclass
class PermissionRequest:
    """Surfaced from transport when permission_mode='prompt' and a tool requests permission."""

    permission_id: str
    options: list[PermissionOption]
    tool_call: ToolCallUpdate
    _resolve: Callable[[str | None], None] | None = dataclass_field(default=None, repr=False)

    def resolve(self, option_id: str | None = None) -> None:
        """Resolve with option_id to approve, or None to deny."""
        if self._resolve is None:
            raise RuntimeError("PermissionRequest has no resolve handler")
        self._resolve(option_id)
```

- [ ] **Step 6: Write test for PermissionRequest**

Add to `tests/test_transport.py`:

```python
from smagentic.agents.acp.transport import PermissionRequest


def test_permission_request_resolve_calls_handler():
    called_with = []
    req = PermissionRequest(
        permission_id="perm-1",
        options=_make_permission_options("allow_once"),
        tool_call=MagicMock(spec=ToolCallUpdate),
        _resolve=lambda opt: called_with.append(opt),
    )
    req.resolve("opt-allow_once")
    assert called_with == ["opt-allow_once"]


def test_permission_request_resolve_none_denies():
    called_with = []
    req = PermissionRequest(
        permission_id="perm-1",
        options=_make_permission_options("allow_once"),
        tool_call=MagicMock(spec=ToolCallUpdate),
        _resolve=lambda opt: called_with.append(opt),
    )
    req.resolve(None)
    assert called_with == [None]


def test_permission_request_without_handler_raises():
    req = PermissionRequest(
        permission_id="perm-1",
        options=[],
        tool_call=MagicMock(spec=ToolCallUpdate),
    )
    with pytest.raises(RuntimeError, match="no resolve handler"):
        req.resolve("x")
```

- [ ] **Step 7: Run tests**

Run: `uv run pytest tests/test_transport.py tests/test_session.py -v`
Expected: PASS

- [ ] **Step 8: Run linters**

Run: `uv run ruff check smagentic/agents/session.py smagentic/agents/acp/transport.py && uv run ruff format --check smagentic/agents/session.py smagentic/agents/acp/transport.py && uv run ty check smagentic/agents/session.py smagentic/agents/acp/transport.py`
Expected: PASS (fix any issues)

- [ ] **Step 9: Commit**

```bash
git add smagentic/agents/session.py smagentic/agents/acp/transport.py tests/test_session.py tests/test_transport.py
git commit -m "feat: add Session.approved_permissions and PermissionRequest dataclass"
```

---

### Task 2: PermissionAction and PermissionRequestSignal

**Files:**
- Modify: `smagentic/actions.py`
- Modify: `smagentic/agents/acp/acp_agent.py`
- Modify: `smagentic/__init__.py`
- Modify: `tests/test_transport.py`
- Modify: `tests/test_fsm.py` (roundtrip test)

- [ ] **Step 1: Write failing test for PermissionAction**

Add to `tests/test_fsm.py` (add imports at top: `from smagentic.actions import PermissionAction` and `from smagentic.agents.acp.transport import PermissionRequest`):

```python
def test_permission_action_roundtrip():
    task = _make_task()
    action = PermissionAction(
        task=task,
        permission_id="perm-123",
        prompt="Bash requests permission",
        options=[{"kind": "allow_once", "name": "allow once", "option_id": "opt-1"}],
    )
    assert_magic_roundtrip(Action, action)


def test_permission_action_resolve():
    task = _make_task()
    called_with = []
    action = PermissionAction(
        task=task,
        permission_id="perm-123",
        prompt="Bash requests permission",
        options=[{"kind": "allow_once", "name": "allow once", "option_id": "opt-1"}],
    )
    action._resolve = lambda opt: called_with.append(opt)
    action.resolve("opt-1")
    assert called_with == ["opt-1"]


def test_permission_action_resolve_without_handler_raises():
    task = _make_task()
    action = PermissionAction(
        task=task,
        permission_id="perm-123",
        prompt="test",
        options=[],
    )
    with pytest.raises(RuntimeError, match="no resolve handler"):
        action.resolve("x")
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fsm.py::test_permission_action_roundtrip -v`
Expected: FAIL — `PermissionAction` not defined

- [ ] **Step 3: Implement PermissionAction**

In `smagentic/actions.py`:

```python
from collections.abc import Callable
from typing import Any

from pydantic import Field, PrivateAttr

from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, TaskStep


class Action(MagicModel, abstract=True):
    task: TaskStep


class NextAction(Action):
    task: PendingTaskStep


class PendingAction(Action):
    task: PendingTaskStep
    prompt: str
    transitions: list[str]


class PermissionAction(Action):
    task: PendingTaskStep
    permission_id: str
    prompt: str = ""
    options: list[dict[str, str]] = Field(default_factory=list)
    _resolve: Callable[[str | None], None] | None = PrivateAttr(default=None)

    def resolve(self, option_id: str | None = None) -> None:
        """Resolve with option_id to approve, or None to deny."""
        if self._resolve is None:
            raise RuntimeError("PermissionAction has no resolve handler")
        self._resolve(option_id)


class StopAction(Action):
    task: FinalizedTaskStep


AnyAction = NextAction | PendingAction | PermissionAction | StopAction
```

- [ ] **Step 4: Add PermissionRequestSignal to acp_agent.py**

Add near the top of `smagentic/agents/acp/acp_agent.py` (after imports, before `_format_messages`):

```python
from smagentic.agents.acp.transport import PermissionRequest


class PermissionRequestSignal(Exception):
    """Raised by AcpAgent.call() when the transport returns a PermissionRequest."""

    def __init__(self, request: PermissionRequest):
        self.request = request
        super().__init__(f"Permission requested: {request.permission_id}")
```

- [ ] **Step 5: Export PermissionAction from __init__.py**

In `smagentic/__init__.py`, update the actions import:

```python
from smagentic.actions import StopAction, PendingAction, PermissionAction, NextAction
```

- [ ] **Step 6: Run tests**

Run: `uv run pytest tests/test_fsm.py -v`
Expected: PASS

- [ ] **Step 7: Run linters**

Run: `uv run ruff check smagentic/actions.py smagentic/agents/acp/acp_agent.py smagentic/__init__.py && uv run ruff format --check smagentic/actions.py smagentic/agents/acp/acp_agent.py && uv run ty check smagentic/actions.py smagentic/agents/acp/acp_agent.py`
Expected: PASS (fix any issues)

- [ ] **Step 8: Commit**

```bash
git add smagentic/actions.py smagentic/agents/acp/acp_agent.py smagentic/__init__.py tests/test_fsm.py
git commit -m "feat: add PermissionAction and PermissionRequestSignal"
```

---

### Task 3: Future-Based Permission Handling in Transport

**Files:**
- Modify: `smagentic/agents/acp/transport.py`
- Modify: `tests/test_transport.py`

- [ ] **Step 1: Write failing tests for prompt mode**

Add to `tests/test_transport.py`:

```python
import asyncio


async def test_prompt_mode_handle_permission_returns_future_result():
    """In prompt mode, _handle_permission awaits a Future. Fulfilling it returns the response."""
    transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="prompt")
    options = _make_permission_options("allow_once", "reject_once")
    tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-1")

    # Run _handle_permission in background; it should block on Future
    task = asyncio.create_task(transport._handle_permission(options, tool_call))
    await asyncio.sleep(0)  # let task start

    assert not task.done(), "_handle_permission should be awaiting the Future"

    # Check that transport has pending permission state
    assert transport._pending_permission is not None
    assert transport._pending_permission_request is not None
    assert transport._permission_event.is_set()

    # Resolve the permission
    from acp.schema import AllowedOutcome, RequestPermissionResponse

    expected = RequestPermissionResponse(
        outcome=AllowedOutcome(outcome="selected", option_id="opt-allow_once")
    )
    transport._pending_permission.set_result(expected)

    result = await task
    assert result == expected


async def test_prompt_mode_stores_permission_request_data():
    transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="prompt")
    options = _make_permission_options("allow_once")
    tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-42")

    task = asyncio.create_task(transport._handle_permission(options, tool_call))
    await asyncio.sleep(0)

    req = transport._pending_permission_request
    assert req is not None
    assert req.permission_id == "perm-tc-42"
    assert req.options == options
    assert req.tool_call is tool_call

    # Clean up: cancel the task
    task.cancel()
    try:
        await task
    except asyncio.CancelledError:
        pass
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_transport.py::test_prompt_mode_handle_permission_returns_future_result -v`
Expected: FAIL — transport has no `_pending_permission` attribute / prompt mode not implemented

- [ ] **Step 3: Implement prompt mode in StdioAcpTransport**

Update `StdioAcpTransport` in `smagentic/agents/acp/transport.py`:

```python
class StdioAcpTransport(AcpTransport):
    command: list[str]
    permission_mode: Literal["allow", "deny", "prompt"] = "allow"

    _client: AcpClient = PrivateAttr(default=None)  # type: ignore[assignment]
    _conn: Any | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)
    _prompt_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _pending_permission: asyncio.Future[RequestPermissionResponse] | None = PrivateAttr(
        default=None
    )
    _pending_permission_request: PermissionRequest | None = PrivateAttr(default=None)
    _permission_event: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _resume_session: Session | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._client = AcpClient(permission_handler=self._handle_permission)

    async def _handle_permission(
        self, options: list[PermissionOption], tool_call: ToolCallUpdate
    ) -> RequestPermissionResponse:
        if self.permission_mode == "deny":
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        if self.permission_mode == "allow":
            allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
            )

        # prompt mode: create Future and wait for external resolution
        permission_id = f"perm-{tool_call.tool_call_id}"
        self._pending_permission_request = PermissionRequest(
            permission_id=permission_id,
            options=options,
            tool_call=tool_call,
        )
        self._pending_permission = asyncio.get_running_loop().create_future()
        self._permission_event.set()
        return await self._pending_permission
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_transport.py::test_prompt_mode_handle_permission_returns_future_result tests/test_transport.py::test_prompt_mode_stores_permission_request_data -v`
Expected: PASS

- [ ] **Step 5: Write failing tests for run() with prompt mode and resolve_permission()**

Add to `tests/test_transport.py`:

```python
async def test_prompt_run_returns_permission_request():
    """run() returns PermissionRequest when agent requests permission in prompt mode."""
    conn = _make_mock_conn(session_id="sess-1")
    cm = _make_spawn_cm(conn)

    # Make conn.prompt block until we cancel it
    prompt_blocker = asyncio.get_running_loop().create_future()
    conn.prompt = AsyncMock(side_effect=lambda **kw: prompt_blocker)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="prompt")
        session = Session()

        # Simulate a permission request arriving during prompt
        async def trigger_permission():
            await asyncio.sleep(0.01)
            options = _make_permission_options("allow_once")
            tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-1")
            # Trigger _handle_permission directly (simulating SDK callback)
            asyncio.create_task(transport._handle_permission(options, tool_call))

        asyncio.create_task(trigger_permission())
        result = await transport.run("hello", session)

    from smagentic.agents.acp.transport import PermissionRequest

    assert isinstance(result, PermissionRequest)
    assert result.permission_id == "perm-tc-1"
    assert result._resolve is not None

    # Clean up
    prompt_blocker.cancel()


async def test_prompt_run_returns_text_when_no_permission():
    """run() returns text string when prompt completes without permission requests."""
    conn = _make_mock_conn(session_id="sess-1")
    cm = _make_spawn_cm(conn)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="prompt")
        session = Session()
        result = await transport.run("hello", session)

    assert isinstance(result, str)


async def test_resolve_permission_fulfils_future():
    transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="prompt")

    # Set up pending permission state
    loop = asyncio.get_running_loop()
    transport._pending_permission = loop.create_future()
    transport._pending_permission_request = MagicMock()
    transport._permission_event.set()

    from acp.schema import AllowedOutcome, RequestPermissionResponse

    response = RequestPermissionResponse(
        outcome=AllowedOutcome(outcome="selected", option_id="opt-1")
    )
    transport.resolve_permission(response)

    assert transport._pending_permission is None
    assert transport._pending_permission_request is None
    assert not transport._permission_event.is_set()


async def test_prompt_run_resumes_after_permission_resolved():
    """After resolve, calling run() again waits for prompt completion."""
    conn = _make_mock_conn(session_id="sess-1")
    cm = _make_spawn_cm(conn)

    # Two-phase prompt: first blocks (triggers permission), then completes
    prompt_blocker = asyncio.get_running_loop().create_future()
    prompt_call_count = 0

    async def mock_prompt(**kw):
        nonlocal prompt_call_count
        prompt_call_count += 1
        await prompt_blocker

    conn.prompt = AsyncMock(side_effect=mock_prompt)

    with patch(_spawn_agent_process, return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"], permission_mode="prompt")
        session = Session()

        # Phase 1: trigger permission during prompt
        async def trigger_permission():
            await asyncio.sleep(0.01)
            options = _make_permission_options("allow_once")
            tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-1")
            asyncio.create_task(transport._handle_permission(options, tool_call))

        asyncio.create_task(trigger_permission())
        result1 = await transport.run("hello", session)

        from smagentic.agents.acp.transport import PermissionRequest

        assert isinstance(result1, PermissionRequest)

        # Resolve permission and complete the prompt
        from acp.schema import AllowedOutcome, RequestPermissionResponse

        result1.resolve("opt-allow_once")
        prompt_blocker.set_result(None)

        # Phase 2: run() again should resume and return collected text
        result2 = await transport.run("", session)
        assert isinstance(result2, str)

    # prompt was only called once (reused the same task)
    assert prompt_call_count == 1
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `uv run pytest tests/test_transport.py::test_prompt_run_returns_permission_request -v`
Expected: FAIL — `run()` doesn't handle prompt mode

- [ ] **Step 7: Implement run() refactor and resolve_permission()**

Update `StdioAcpTransport` methods in `smagentic/agents/acp/transport.py`:

```python
    def _make_option_resolver(self) -> Callable[[str | None], None]:
        def _resolve(option_id: str | None) -> None:
            if option_id is None:
                resp = RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
            else:
                resp = RequestPermissionResponse(
                    outcome=AllowedOutcome(outcome="selected", option_id=option_id)
                )
            self.resolve_permission(resp)

        return _resolve

    def resolve_permission(self, response: RequestPermissionResponse) -> None:
        future = self._pending_permission
        if future is not None and not future.done():
            future.set_result(response)
        self._pending_permission = None
        self._pending_permission_request = None
        self._permission_event.clear()

    async def run(self, input: str, session: Session) -> str | PermissionRequest:
        await self._ensure_connected()
        assert self._conn is not None

        if session.session_id is None:
            new_session = await self._conn.new_session(cwd=os.getcwd(), mcp_servers=[])
            session.session_id = new_session.session_id

        if self.permission_mode == "prompt":
            return await self._run_with_permissions(input, session)

        # allow/deny: simple direct call (unchanged behavior)
        self._client.reset()
        await self._conn.prompt(
            session_id=session.session_id,
            prompt=[text_block(input)],
        )
        return self._client.collected()

    async def _run_with_permissions(self, input: str, session: Session) -> str | PermissionRequest:
        if self._prompt_task is None:
            self._client.reset()
            self._permission_event.clear()
            self._prompt_task = asyncio.create_task(
                self._conn.prompt(session_id=session.session_id, prompt=[text_block(input)])
            )

        event_waiter = asyncio.create_task(self._permission_event.wait())
        done, _ = await asyncio.wait(
            {self._prompt_task, event_waiter},
            return_when=asyncio.FIRST_COMPLETED,
        )

        if self._prompt_task in done:
            self._prompt_task.result()  # propagate exceptions
            self._prompt_task = None
            event_waiter.cancel()
            return self._client.collected()

        # Permission request pending
        event_waiter.cancel()
        req = self._pending_permission_request
        assert req is not None
        req._resolve = self._make_option_resolver()
        self._resume_session = session
        return req

    async def close(self) -> None:
        if self._prompt_task is not None:
            self._prompt_task.cancel()
            try:
                await self._prompt_task
            except asyncio.CancelledError:
                pass
            self._prompt_task = None
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None
```

Also add `import asyncio` at the top of the file.

- [ ] **Step 8: Run tests**

Run: `uv run pytest tests/test_transport.py -v`
Expected: PASS (all existing + new tests)

- [ ] **Step 9: Run linters**

Run: `uv run ruff check smagentic/agents/acp/transport.py && uv run ruff format --check smagentic/agents/acp/transport.py && uv run ty check smagentic/agents/acp/transport.py`
Expected: PASS

- [ ] **Step 10: Commit**

```bash
git add smagentic/agents/acp/transport.py tests/test_transport.py
git commit -m "feat: Future-based permission handling with prompt mode in transport"
```

---

### Task 4: AcpAgent Permission Propagation and Session Resume

**Files:**
- Modify: `smagentic/agents/agent.py`
- Modify: `smagentic/agents/acp/acp_agent.py`
- Create: `tests/test_acp_agent.py`

- [ ] **Step 1: Write failing test for PermissionRequestSignal**

Create `tests/test_acp_agent.py`:

```python
from unittest.mock import AsyncMock, MagicMock

import pytest
from acp.interfaces import PermissionOption, ToolCallUpdate

from smagentic.agents.acp.acp_agent import AcpAgent, PermissionRequestSignal
from smagentic.agents.acp.transport import AcpTransport, PermissionRequest
from smagentic.agents.session import Session
from smagentic.messages import UserMessage


class MockAcpTransport(AcpTransport):
    """Transport that returns a configurable sequence of results."""

    def __init__(self, results: list[str | PermissionRequest]):
        super().__init__()
        self._results = list(results)
        self._call_count = 0

    async def run(self, input: str, session: Session) -> str | PermissionRequest:
        result = self._results[self._call_count]
        self._call_count += 1
        if session.session_id is None:
            session.session_id = "mock-session"
        return result

    async def close(self) -> None:
        pass


def _make_permission_request(permission_id: str = "perm-1") -> PermissionRequest:
    options = [
        PermissionOption(kind="allow_once", name="allow once", option_id="opt-allow_once")
    ]
    tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-1")
    return PermissionRequest(
        permission_id=permission_id,
        options=options,
        tool_call=tool_call,
        _resolve=lambda opt: None,
    )


async def test_acp_agent_raises_permission_signal():
    """AcpAgent.call() raises PermissionRequestSignal when transport returns PermissionRequest."""
    perm_req = _make_permission_request()
    transport = MockAcpTransport(results=[perm_req])
    agent = AcpAgent(name="test", transport=transport, system_prompt="test")

    messages = [UserMessage(message="do something")]
    with pytest.raises(PermissionRequestSignal) as exc_info:
        await agent.call(messages)

    assert exc_info.value.request is perm_req


async def test_acp_agent_returns_text_normally():
    """AcpAgent.call() returns normally when transport returns a string."""
    transport = MockAcpTransport(results=["I did the thing."])
    agent = AcpAgent(name="test", transport=transport, system_prompt="test")

    messages = [UserMessage(message="do something")]
    response, results = await agent.call(messages)

    assert "I did the thing" in response.get_text()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_acp_agent.py::test_acp_agent_raises_permission_signal -v`
Expected: FAIL — `PermissionRequestSignal` not raised

- [ ] **Step 3: Add Agent.create_session() base method**

In `smagentic/agents/agent.py`, add the method to the `Agent` class:

```python
    def create_session(self) -> Session:
        return Session()
```

Ensure `Session` is imported at the top of the file.

- [ ] **Step 4: Implement PermissionRequest detection in AcpAgent.call()**

In `smagentic/agents/acp/acp_agent.py`, modify `AcpAgent.call()` to detect `PermissionRequest`:

```python
    async def call(
        self, messages: list[Message], *extra_tools: Tool, session: Session | None = None
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        _session = session or Session()
        all_tools = list(extra_tools)
        tool_map = {t.name: t for t in all_tools}

        while True:
            prefix_parts = [p for p in [self.system_prompt, _build_tool_preamble(all_tools)] if p]
            prefix = "\n\n".join(prefix_parts)
            new_messages = messages[_session.messages_sent_count :]
            run_input = _format_messages(new_messages, prefix=prefix)

            try:
                result = await self.transport.run(run_input, _session)
            except Exception as exc:
                log.exception("ACP transport run failed")
                return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

            if isinstance(result, PermissionRequest):
                raise PermissionRequestSignal(result)

            response_text = result
            response = AssistantMessage(content=[TextContent(text=response_text)])
            messages.append(response)
            _session.messages_sent_count = len(messages)

            parsed = _parse_tool_call_line(response_text)
            if parsed is None:
                return response, []

            name, kwargs = parsed
            tool = tool_map.get(name)
            call_id = f"acp-{_session.messages_sent_count}"

            if tool is None:
                error_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=f"Error: unknown tool '{name}'",
                    is_error=True,
                )
                return response, [error_result]

            try:
                if inspect.iscoroutinefunction(tool.handler):
                    output = await tool.handler(**kwargs)
                else:
                    output = await asyncio.to_thread(tool.get_callable(), **kwargs)
                tool_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=output,
                    return_to_workflow=tool.return_to_workflow,
                )
            except Exception as exc:
                log.exception("Tool '%s' raised", name)
                tool_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=f"Error: {exc}",
                    is_error=True,
                    return_to_workflow=tool.return_to_workflow,
                )

            if tool_result.return_to_workflow:
                return response, [tool_result]

            messages.append(ToolMessage(tool_results=[tool_result]))
```

- [ ] **Step 5: Override create_session() in AcpAgent**

Add to `AcpAgent` class:

```python
    def create_session(self) -> Session:
        resume = getattr(self.transport, "_resume_session", None)
        if resume is not None:
            self.transport._resume_session = None  # type: ignore[union-attr]
            return resume
        return Session()
```

- [ ] **Step 6: Write test for create_session()**

Add to `tests/test_acp_agent.py`:

```python
async def test_acp_agent_create_session_fresh():
    transport = MockAcpTransport(results=[])
    agent = AcpAgent(name="test", transport=transport, system_prompt="test")
    session = agent.create_session()
    assert session.session_id is None
    assert session.messages_sent_count == 0


async def test_acp_agent_create_session_resumes():
    transport = MockAcpTransport(results=[])
    resumed = Session(session_id="sess-1", messages_sent_count=5)
    transport._resume_session = resumed
    agent = AcpAgent(name="test", transport=transport, system_prompt="test")

    session = agent.create_session()
    assert session is resumed
    assert session.session_id == "sess-1"

    # Second call should return fresh session (resume consumed)
    session2 = agent.create_session()
    assert session2.session_id is None
```

- [ ] **Step 7: Run tests**

Run: `uv run pytest tests/test_acp_agent.py -v`
Expected: PASS

- [ ] **Step 8: Run linters**

Run: `uv run ruff check smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py && uv run ruff format --check smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py && uv run ty check smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py tests/test_acp_agent.py
git commit -m "feat: AcpAgent raises PermissionRequestSignal and supports session resume"
```

---

### Task 5: FSM Layer — State Return Type, process_step, AgentState

**Files:**
- Modify: `smagentic/workflows/fsm/states.py`
- Modify: `smagentic/workflows/fsm/agent_state.py`
- Modify: `smagentic/workflows/fsm/fsm.py`
- Modify: `tests/test_fsm.py`

- [ ] **Step 1: Write failing test for process_step returning PermissionAction**

Add to `tests/test_fsm.py` (add imports: `from smagentic.actions import PermissionAction`, `from smagentic.agents.acp.acp_agent import PermissionRequestSignal`, `from smagentic.agents.acp.transport import PermissionRequest`):

```python
async def test_agent_state_returns_permission_action_on_signal():
    """AgentState.execute() catches PermissionRequestSignal and returns PermissionAction."""
    from unittest.mock import MagicMock as MM
    from acp.interfaces import PermissionOption, ToolCallUpdate

    perm_req = PermissionRequest(
        permission_id="perm-tc-1",
        options=[PermissionOption(kind="allow_once", name="allow once", option_id="opt-1")],
        tool_call=MM(spec=ToolCallUpdate, tool_call_id="tc-1", title="Bash", kind="execute"),
        _resolve=lambda opt: None,
    )
    signal = PermissionRequestSignal(perm_req)

    # Create agent that raises the signal on call()
    async def mock_call(messages, *tools, session=None):
        raise signal

    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="test")
    agent.call = mock_call

    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result, PermissionAction)
    assert result.permission_id == "perm-tc-1"
    assert result.options == [{"kind": "allow_once", "name": "allow once", "option_id": "opt-1"}]


async def test_smw_process_step_passes_through_permission_action():
    """process_step() returns PermissionAction directly when execute() returns one."""
    from unittest.mock import MagicMock as MM
    from acp.interfaces import PermissionOption, ToolCallUpdate

    perm_req = PermissionRequest(
        permission_id="perm-tc-1",
        options=[PermissionOption(kind="allow_once", name="allow once", option_id="opt-1")],
        tool_call=MM(spec=ToolCallUpdate, tool_call_id="tc-1", title="Bash", kind="execute"),
        _resolve=lambda opt: None,
    )
    signal = PermissionRequestSignal(perm_req)

    async def mock_call(messages, *tools, session=None):
        raise signal

    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="test")
    agent.call = mock_call

    workflow = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, state_prompt="do work", transitions=["done"]),
            "done": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    )
    assert isinstance(action, PermissionAction)
    assert action.permission_id == "perm-tc-1"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fsm.py::test_agent_state_returns_permission_action_on_signal -v`
Expected: FAIL — `AgentState.execute()` doesn't catch `PermissionRequestSignal`

- [ ] **Step 3: Widen State.execute() return type**

In `smagentic/workflows/fsm/states.py`, update the `execute` method signature on `State`:

```python
from smagentic.actions import Action


class State(NamedMagicModel, abstract=True):
    prompt: str = ""
    file_access: FileAccess = FileAccess.NONE

    def get_transitions(self) -> list[str]:
        return []

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        raise NotImplementedError
```

Update `TerminalState.execute`, `UserState.execute`, and `MethodState.execute` return type annotations to match:

```python
    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
```

(The implementations remain unchanged — they still return `PendingTaskStep` or `FinalizedTaskStep`, which are valid subtypes of the union.)

- [ ] **Step 4: Update AgentState.execute() to catch PermissionRequestSignal**

In `smagentic/workflows/fsm/agent_state.py`:

```python
from smagentic.actions import Action, PermissionAction
from smagentic.agents.acp.acp_agent import PermissionRequestSignal
from smagentic.agents.agent import Agent
from smagentic.agents.session import Session
from smagentic.messages import Message, UserMessage
from smagentic.task import FinalizedTaskStep, PendingTaskStep
from smagentic.tool import Tool
from smagentic.workflows.fsm.states import State


class AgentState(State):
    """State that runs an agent loop until the transition tool is called."""

    MAX_HINTS: ClassVar[int] = 20

    agent: Agent
    state_prompt: str
    transitions: list[str]

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        transition_tool = make_transition_tool(self.transitions)
        session = self.agent.create_session()
        messages: list[Message] = [UserMessage(message=task.previous.message)]

        hints = 0

        while True:
            try:
                response, transition_calls = await self.agent.call(
                    messages, transition_tool, session=session
                )
            except PermissionRequestSignal as sig:
                req = sig.request
                action = PermissionAction(
                    task=task,
                    permission_id=req.permission_id,
                    prompt=f"{getattr(req.tool_call, 'title', None) or 'Tool'} requests permission",
                    options=[
                        {"kind": o.kind, "name": o.name, "option_id": o.option_id}
                        for o in req.options
                    ],
                )
                action._resolve = req.resolve
                return action

            if not transition_calls:
                hints += 1
                messages.append(
                    UserMessage(
                        message="No transition: please use the transition tool when you are done processing."
                    )
                )
            elif len(transition_calls) > 1:
                hints += 1
                messages.append(
                    UserMessage(
                        message="Ambiguous transition: please call the transition tool at most once."
                    )
                )
            else:
                transition = transition_calls[0].result
                if not isinstance(transition, TransitionCall):
                    raise ValueError
                return task.finalize(
                    message=transition.message, context_updates=transition.context_updates
                ).next_task(transition.to_state)

            if hints > AgentState.MAX_HINTS:
                raise RuntimeError("AgentState did not exit correctly")
```

- [ ] **Step 5: Update process_step() to handle Action returns**

In `smagentic/workflows/fsm/fsm.py`:

```python
    async def process_step(self, step: PendingTaskStep) -> Action:
        if step.workflow_name != self.name:
            raise ValueError(f"Mismatched workflow names {step.workflow_name} != {self.name}")
        if step.state_name not in self.states:
            raise ValueError(f"State {step.state_name} not defined in workflow {self.name}")

        state = self.states[step.state_name]
        result = await state.execute(step)

        # If execute() returned an Action directly (e.g. PermissionAction), pass through
        if isinstance(result, Action):
            return result

        next_step = result
        next_state = self.states[next_step.state_name]

        if isinstance(next_step, FinalizedTaskStep):
            return StopAction(task=next_step)
        elif isinstance(next_state, UserState):
            return PendingAction(
                task=next_step, prompt=next_state.prompt, transitions=next_state.transitions
            )
        else:
            return NextAction(task=next_step)
```

- [ ] **Step 6: Run tests**

Run: `uv run pytest tests/test_fsm.py -v`
Expected: PASS (all existing + new tests)

- [ ] **Step 7: Run linters**

Run: `uv run ruff check smagentic/workflows/fsm/states.py smagentic/workflows/fsm/agent_state.py smagentic/workflows/fsm/fsm.py && uv run ruff format --check smagentic/workflows/fsm/ && uv run ty check smagentic/workflows/fsm/`
Expected: PASS

- [ ] **Step 8: Commit**

```bash
git add smagentic/workflows/fsm/states.py smagentic/workflows/fsm/agent_state.py smagentic/workflows/fsm/fsm.py tests/test_fsm.py
git commit -m "feat: FSM handles PermissionAction from AgentState through process_step"
```

---

### Task 6: Full Test Suite, Exports, and Final Checks

**Files:**
- Modify: `smagentic/__init__.py` (verify exports)
- All test files

- [ ] **Step 1: Run complete test suite**

Run: `uv run pytest -v`
Expected: PASS

- [ ] **Step 2: Run full linter suite**

Run: `uv run ruff check . --fix && uv run ruff format . && uv run ty check .`
Expected: PASS (fix any issues)

- [ ] **Step 3: Run pre-commit hooks**

Run: `uv run prek run --all-files`
Expected: PASS

- [ ] **Step 4: Commit any remaining fixes**

```bash
git add -A
git commit -m "chore: lint fixes and finalize interactive permission handling"
```

---

## Design Notes

### Process Lifecycle (Future Enhancement)

The current implementation handles the happy path: the ACP process stays alive throughout the permission flow. For robustness, a future enhancement should add:

1. **Per-process outstanding permission map**: Track permission requests by ID so that if the process dies and restarts, a late user response can be matched to the request.
2. **Stale permission detection**: If `resolve()` is called but `_prompt_task` is gone (process died), augment the task metadata and resubmit rather than silently dropping.

### Session Resume Flow

When `PermissionAction` is returned and the caller re-submits `action.task`:
1. `AgentState.execute()` calls `agent.create_session()`
2. `AcpAgent.create_session()` returns the `_resume_session` stored by the transport
3. `agent.call()` passes this session to `transport.run()`
4. `transport.run()` sees `_prompt_task` is active → skips sending new prompt → waits for completion or next permission
5. The resumed session's `messages_sent_count` ensures no messages are re-sent

### Caller Usage Pattern

```python
runner = Runner()
async with runner.start(workflow):
    initial = workflow.process_initial_step(InitialTaskStep.create(workflow.name, message))
    future = await runner.submit(initial)
    while True:
        action = await future
        if isinstance(action, PermissionAction):
            # Present to user, get option_id
            action.resolve(chosen_option_id)
            future = await runner.submit(action.task)
        elif isinstance(action, StopAction):
            break
```

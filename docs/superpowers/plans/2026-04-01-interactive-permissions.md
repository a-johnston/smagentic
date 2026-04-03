# Interactive ACP Permission Handling Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a `"prompt"` permission mode to `StdioAcpTransport` that pauses execution, surfaces permission requests to the workflow caller as `PermissionAction`, and resumes when the user responds. Policy-based auto-approve/deny (via `Permissions`) runs first.

**Architecture:**
1. **Policy check** — `_handle_permission` looks up the tool's kind from `_active_tool_calls`, creates a `PermissionRequest` and tests it against `session.permissions`. If a policy matches, auto-approve/deny immediately.
2. **Interactive prompt** — if no policy matches and `permission_mode="prompt"`, `request_permission` awaits an `asyncio.Future`. `transport.run()` wraps `conn.prompt()` in `asyncio.create_task` and uses `asyncio.wait` to detect pending prompts via an `asyncio.Event`. Returns a `PermissionPrompt` up through `AcpAgent` (via exception) → `AgentState` → FSM → Runner → caller.
3. **Resume** — caller calls `action.resolve(option_id)` → Future fulfilled → `request_permission` unblocks → agent continues. Session stored on transport for re-entry.

**Naming:**
- `PermissionRequest` (in `permissions.py`) — policy-check model with `tool_kind: ToolKind`
- `PermissionPrompt` (in `transport.py`) — interactive prompt dataclass surfaced to caller
- `PermissionAction` (in `actions.py`) — workflow action wrapping `PermissionPrompt`
- `PermissionRequestSignal` (in `acp_agent.py`) — exception propagating `PermissionPrompt` through `AcpAgent.call()`

**Tech Stack:** Python 3.14, asyncio, Pydantic (MagicModel), agent-client-protocol SDK, pytest-asyncio

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `smagentic/agents/session.py` | Fix bug | `pydantic.Field` → `dataclasses.field` |
| `smagentic/agents/permissions.py` | Implement | `Permission` subclasses + `KindPermission` base; implement `ReadPermission.matches()` |
| `smagentic/agents/acp/transport.py` | Modify | `PermissionPrompt` dataclass; `_map_tool_kind()`; `permission_mode: "prompt"`; Future-based flow; `asyncio.wait` in `run()`; `resolve_permission()` |
| `smagentic/agents/acp/acp_agent.py` | Modify | `PermissionRequestSignal`; detect `PermissionPrompt` in `call()`; `create_session()` override; remove unused `permissions` param |
| `smagentic/agents/agent.py` | Modify | Add `create_session() -> Session` base method |
| `smagentic/actions.py` | Modify | `PermissionAction` with `resolve()` |
| `smagentic/workflows/fsm/states.py` | Modify | Widen `execute()` return type to include `Action` |
| `smagentic/workflows/fsm/agent_state.py` | Modify | Catch `PermissionRequestSignal`, return `PermissionAction`, use `create_session()` |
| `smagentic/workflows/fsm/fsm.py` | Modify | Handle `Action` return from `execute()` in `process_step()` |
| `smagentic/__init__.py` | Modify | Export `PermissionAction` |
| `tests/agents/test_session.py` | Modify | Test `permissions` field |
| `tests/agents/test_permissions.py` | Create | Tests for `Permission` subclasses, `Permissions.test()` |
| `tests/agents/acp/test_transport.py` | Modify | Tests for prompt mode, Future handling, resolve, policy integration |
| `tests/agents/acp/test_acp_agent.py` | Modify | Tests for `PermissionRequestSignal` propagation |
| `tests/test_fsm.py` | Modify | Tests for `PermissionAction` routing through FSM |

---

### Task 1: Fix Session Bug and Implement Permission Subclasses

**Files:**
- Fix: `smagentic/agents/session.py`
- Implement: `smagentic/agents/permissions.py`
- Create: `tests/agents/test_permissions.py`
- Modify: `tests/agents/test_session.py`

- [ ] **Step 1: Write failing test for Session.permissions**

Add to `tests/agents/test_session.py`:

```python
from smagentic.agents.permissions import Permissions


def test_session_permissions_default():
    s = Session()
    assert isinstance(s.permissions, Permissions)
    assert s.permissions.permissions == []


def test_session_permissions_can_be_passed():
    perms = Permissions()
    s = Session(permissions=perms)
    assert s.permissions is perms
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/agents/test_session.py -v`
Expected: FAIL — `s.permissions` is a `FieldInfo` object, not a `Permissions()` instance

- [ ] **Step 3: Fix Session.permissions dataclass field**

In `smagentic/agents/session.py`, replace `pydantic.Field` with `dataclasses.field`:

```python
from dataclasses import dataclass, field

from smagentic.agents.permissions import Permissions


@dataclass
class Session:
    session_id: str | None = None
    messages_sent_count: int = 0
    permissions: Permissions = field(default_factory=Permissions)
```

- [ ] **Step 4: Run session tests**

Run: `uv run pytest tests/agents/test_session.py -v`
Expected: PASS

- [ ] **Step 5: Write failing tests for Permission subclasses**

Create `tests/agents/test_permissions.py`:

```python
import pytest

from smagentic.agents.permissions import (
    KindPermission,
    Permission,
    PermissionRequest,
    Permissions,
    ReadPermission,
)
from smagentic.tool import ToolKind


def _req(kind: ToolKind) -> PermissionRequest:
    return PermissionRequest(tool_kind=kind)


def test_kind_permission_matches_exact_kind():
    p = KindPermission(kind=ToolKind.Read, allowed=True)
    assert p.matches(_req(ToolKind.Read))
    assert not p.matches(_req(ToolKind.Execute))


def test_read_permission_matches_read():
    p = ReadPermission(allowed=True)
    assert p.matches(_req(ToolKind.Read))
    assert not p.matches(_req(ToolKind.Edit))


def test_edit_permission_matches_edit():
    from smagentic.agents.permissions import EditPermission

    p = EditPermission(allowed=True)
    assert p.matches(_req(ToolKind.Edit))
    assert not p.matches(_req(ToolKind.Read))


def test_execute_permission_matches_execute():
    from smagentic.agents.permissions import ExecutePermission

    p = ExecutePermission(allowed=True)
    assert p.matches(_req(ToolKind.Execute))
    assert not p.matches(_req(ToolKind.Read))


def test_permissions_test_returns_none_when_empty():
    perms = Permissions()
    assert perms.test(_req(ToolKind.Read)) is None


def test_permissions_test_last_matching_wins():
    perms = Permissions(permissions=[
        KindPermission(kind=ToolKind.Read, allowed=True),
        KindPermission(kind=ToolKind.Read, allowed=False),
    ])
    assert perms.test(_req(ToolKind.Read)) is False


def test_permissions_test_non_matching_skipped():
    perms = Permissions(permissions=[
        KindPermission(kind=ToolKind.Execute, allowed=False),
        KindPermission(kind=ToolKind.Read, allowed=True),
    ])
    assert perms.test(_req(ToolKind.Read)) is True
    assert perms.test(_req(ToolKind.Execute)) is False
    assert perms.test(_req(ToolKind.Fetch)) is None
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `uv run pytest tests/agents/test_permissions.py -v`
Expected: FAIL — `KindPermission`, `EditPermission`, `ExecutePermission` not defined; `ReadPermission.matches()` not implemented

- [ ] **Step 7: Implement Permission subclasses**

In `smagentic/agents/permissions.py`:

```python
from abc import abstractmethod
from typing import Any

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.tool import ToolKind


class PermissionRequest(MagicModel):
    tool_kind: ToolKind


class Permission(MagicModel, abstract=True):
    allowed: bool

    @abstractmethod
    def matches(self, request: PermissionRequest) -> bool:
        raise NotImplementedError


class KindPermission(Permission):
    """Matches permission requests by exact tool kind."""

    kind: ToolKind

    def matches(self, request: PermissionRequest) -> bool:
        return request.tool_kind == self.kind


class ReadPermission(KindPermission, key="read"):
    kind: ToolKind = Field(default=ToolKind.Read)


class EditPermission(KindPermission, key="edit"):
    kind: ToolKind = Field(default=ToolKind.Edit)


class DeletePermission(KindPermission, key="delete"):
    kind: ToolKind = Field(default=ToolKind.Delete)


class MovePermission(KindPermission, key="move"):
    kind: ToolKind = Field(default=ToolKind.Move)


class SearchPermission(KindPermission, key="search"):
    kind: ToolKind = Field(default=ToolKind.Search)


class ExecutePermission(KindPermission, key="execute"):
    kind: ToolKind = Field(default=ToolKind.Execute)


class FetchPermission(KindPermission, key="fetch"):
    kind: ToolKind = Field(default=ToolKind.Fetch)


class Permissions(MagicModel):
    permissions: list[Permission] = Field(default_factory=list)

    def test(self, request: PermissionRequest) -> bool | None:
        """Returns the last matching permission's allowed value, or None if no match."""
        for permission in reversed(self.permissions):
            if permission.matches(request):
                return permission.allowed
        return None

    def add_permission(self, permission: Permission) -> None:
        self.permissions.append(permission)
```

- [ ] **Step 8: Run tests**

Run: `uv run pytest tests/agents/test_permissions.py tests/agents/test_session.py -v`
Expected: PASS

- [ ] **Step 9: Run full suite to check for regressions**

Run: `uv run pytest -q`
Expected: PASS

- [ ] **Step 10: Run linters**

Run: `uv run ruff check smagentic/agents/permissions.py smagentic/agents/session.py && uv run ruff format --check smagentic/agents/ && uv run ty check smagentic/agents/permissions.py smagentic/agents/session.py`
Expected: PASS

- [ ] **Step 11: Commit**

```bash
git add smagentic/agents/permissions.py smagentic/agents/session.py tests/agents/test_permissions.py tests/agents/test_session.py
git commit -m "feat: implement Permission subclasses and fix Session.permissions dataclass field"
```

---

### Task 2: PermissionAction and PermissionRequestSignal

**Files:**
- Modify: `smagentic/actions.py`
- Modify: `smagentic/__init__.py`
- Modify: `tests/test_fsm.py`

- [ ] **Step 1: Write failing tests for PermissionAction**

Add to `tests/test_fsm.py` (add import: `from smagentic.actions import PermissionAction`):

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
    called_with: list[str | None] = []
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
    action = PermissionAction(task=task, permission_id="p", prompt="", options=[])
    with pytest.raises(RuntimeError, match="no resolve handler"):
        action.resolve()
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fsm.py::test_permission_action_roundtrip -v`
Expected: FAIL — `PermissionAction` not defined

- [ ] **Step 3: Implement PermissionAction**

In `smagentic/actions.py`:

```python
from collections.abc import Callable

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
        """Approve with option_id, or pass None to deny."""
        if self._resolve is None:
            raise RuntimeError("PermissionAction has no resolve handler")
        self._resolve(option_id)


class StopAction(Action):
    task: FinalizedTaskStep


AnyAction = NextAction | PendingAction | PermissionAction | StopAction
```

- [ ] **Step 4: Export PermissionAction**

In `smagentic/__init__.py`:

```python
from smagentic.actions import StopAction, PendingAction, PermissionAction, NextAction
```

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/test_fsm.py -v`
Expected: PASS

- [ ] **Step 6: Run linters**

Run: `uv run ruff check smagentic/actions.py smagentic/__init__.py && uv run ruff format --check smagentic/actions.py && uv run ty check smagentic/actions.py`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add smagentic/actions.py smagentic/__init__.py tests/test_fsm.py
git commit -m "feat: add PermissionAction with resolve() method"
```

---

### Task 3: PermissionPrompt Dataclass and Transport Future-Based Handling

**Files:**
- Modify: `smagentic/agents/acp/transport.py`
- Modify: `tests/agents/acp/test_transport.py`

- [ ] **Step 1: Write failing tests for PermissionPrompt and prompt mode**

Add to `tests/agents/acp/test_transport.py`:

```python
import asyncio
from unittest.mock import MagicMock

import pytest
from acp.interfaces import PermissionOption, ToolCallUpdate
from acp.schema import AllowedOutcome, DeniedOutcome, RequestPermissionResponse

from smagentic.agents.acp.transport import PermissionPrompt, StdioAcpTransport
from smagentic.agents.permissions import ExecutePermission, Permissions, ReadPermission
from smagentic.agents.session import Session
from smagentic.tool import ToolKind


def _make_options(*kinds: str) -> list[PermissionOption]:
    return [
        PermissionOption(kind=k, name=k.replace("_", " "), option_id=f"opt-{k}")
        for k in kinds
    ]


def _make_tool_call(tool_call_id: str = "tc-1") -> ToolCallUpdate:
    return MagicMock(spec=ToolCallUpdate, tool_call_id=tool_call_id, kind="execute")


async def test_map_tool_kind_known():
    from smagentic.agents.acp.transport import _map_tool_kind
    from acp.schema import ToolKind as AcpToolKind

    assert _map_tool_kind(AcpToolKind("read")) == ToolKind.Read
    assert _map_tool_kind(AcpToolKind("execute")) == ToolKind.Execute
    assert _map_tool_kind(AcpToolKind("edit")) == ToolKind.Edit


async def test_map_tool_kind_unknown_maps_to_other():
    from smagentic.agents.acp.transport import _map_tool_kind
    from acp.schema import ToolKind as AcpToolKind

    assert _map_tool_kind(AcpToolKind("think")) == ToolKind.Other
    assert _map_tool_kind(AcpToolKind("switch_mode")) == ToolKind.Other
    assert _map_tool_kind(None) == ToolKind.Other


async def test_permission_prompt_resolve_calls_handler():
    called_with: list[str | None] = []
    prompt = PermissionPrompt(
        permission_id="perm-1",
        title="Bash",
        kind=ToolKind.Execute,
        options=_make_options("allow_once"),
        tool_call=_make_tool_call(),
        _resolve=lambda opt: called_with.append(opt),
    )
    prompt.resolve("opt-allow_once")
    assert called_with == ["opt-allow_once"]


async def test_permission_prompt_without_handler_raises():
    prompt = PermissionPrompt(
        permission_id="p",
        title="",
        kind=ToolKind.Other,
        options=[],
        tool_call=_make_tool_call(),
    )
    with pytest.raises(RuntimeError, match="no resolve handler"):
        prompt.resolve()


async def test_handle_permission_policy_allow(mock_transport):
    """Policy allow bypasses permission_mode."""
    transport = StdioAcpTransport(command=["x"], permission_mode="deny")
    session = Session(permissions=Permissions(permissions=[ReadPermission(allowed=True)]))
    transport._current_session = session
    options = _make_options("allow_once", "reject_once")
    tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-1", kind="read")

    result = await transport._handle_permission(options, tool_call)
    assert isinstance(result.outcome, AllowedOutcome)


async def test_handle_permission_policy_deny(mock_transport):
    """Policy deny bypasses permission_mode."""
    transport = StdioAcpTransport(command=["x"], permission_mode="allow")
    session = Session(permissions=Permissions(permissions=[ExecutePermission(allowed=False)]))
    transport._current_session = session
    options = _make_options("allow_once", "reject_once")
    tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-1", kind="execute")

    result = await transport._handle_permission(options, tool_call)
    assert isinstance(result.outcome, DeniedOutcome)


async def test_handle_permission_prompt_mode_creates_future():
    """In prompt mode with no policy match, _handle_permission awaits a Future."""
    transport = StdioAcpTransport(command=["x"], permission_mode="prompt")
    session = Session()
    transport._current_session = session
    options = _make_options("allow_once")
    tool_call = MagicMock(spec=ToolCallUpdate, tool_call_id="tc-1", kind="execute")

    task = asyncio.create_task(transport._handle_permission(options, tool_call))
    await asyncio.sleep(0)

    assert not task.done()
    assert transport._pending_permission is not None
    assert transport._permission_event.is_set()
    prompt = transport._pending_permission_request
    assert prompt is not None
    assert prompt.kind == ToolKind.Execute

    # Resolve and verify
    from acp.schema import AllowedOutcome, RequestPermissionResponse
    transport._pending_permission.set_result(
        RequestPermissionResponse(outcome=AllowedOutcome(outcome="selected", option_id="opt-allow_once"))
    )
    result = await task
    assert isinstance(result.outcome, AllowedOutcome)


async def test_resolve_permission_fulfils_future_and_clears_state():
    transport = StdioAcpTransport(command=["x"], permission_mode="prompt")
    loop = asyncio.get_running_loop()
    transport._pending_permission = loop.create_future()
    transport._pending_permission_request = MagicMock()
    transport._permission_event.set()

    response = RequestPermissionResponse(
        outcome=AllowedOutcome(outcome="selected", option_id="opt-1")
    )
    transport.resolve_permission(response)

    assert transport._pending_permission is None
    assert transport._pending_permission_request is None
    assert not transport._permission_event.is_set()
```

(Note: `mock_transport` fixture in the existing test file already sets up the mock connection; tests that call `_handle_permission` directly don't need it.)

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/agents/acp/test_transport.py::test_map_tool_kind_known -v`
Expected: FAIL — `_map_tool_kind` not defined

- [ ] **Step 3: Implement PermissionPrompt and transport changes**

Update `smagentic/agents/acp/transport.py`:

```python
import asyncio
import os
from abc import abstractmethod
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field as dataclass_field
from typing import Any, Literal

from acp import (
    CreateTerminalResponse,
    ReadTextFileResponse,
    TerminalOutputResponse,
    WaitForTerminalExitResponse,
    spawn_agent_process,
    text_block,
)
from acp.interfaces import (
    AgentMessageChunk,
    AgentPlanUpdate,
    AgentThoughtChunk,
    AvailableCommandsUpdate,
    Client,
    ConfigOptionUpdate,
    CurrentModeUpdate,
    PermissionOption,
    SessionInfoUpdate,
    ToolCallProgress,
    ToolCallStart,
    ToolCallUpdate,
    UsageUpdate,
    UserMessageChunk,
)
from acp.schema import (
    AllowedOutcome,
    DeniedOutcome,
    EnvVariable,
    RequestPermissionResponse,
)
from acp.schema import ToolKind as AcpToolKind
from pydantic import PrivateAttr

from smagentic.agents.acp.unified_tool_call import UnifiedToolCall
from smagentic.agents.permissions import PermissionRequest, Permissions
from smagentic.agents.session import Session
from smagentic.magic import MagicModel
from smagentic.tool import ToolKind

log = __import__("logging").getLogger(__name__)

_PermissionHandler = Callable[
    [list[PermissionOption], ToolCallUpdate],
    Coroutine[Any, Any, RequestPermissionResponse],
]


def _map_tool_kind(acp_kind: AcpToolKind | None) -> ToolKind:
    """Map acp.schema.ToolKind to smagentic.tool.ToolKind. Unknown kinds map to Other."""
    if acp_kind is None:
        return ToolKind.Other
    try:
        return ToolKind(str(acp_kind))
    except ValueError:
        return ToolKind.Other


@dataclass
class PermissionPrompt:
    """Interactive permission request surfaced to the workflow caller."""

    permission_id: str
    title: str
    kind: ToolKind
    options: list[PermissionOption]
    tool_call: ToolCallUpdate
    _resolve: Callable[[str | None], None] | None = dataclass_field(default=None, repr=False)

    def resolve(self, option_id: str | None = None) -> None:
        """Approve with option_id, or pass None to deny."""
        if self._resolve is None:
            raise RuntimeError("PermissionPrompt has no resolve handler")
        self._resolve(option_id)


class AcpClient(Client):
    def __init__(self, permission_handler: _PermissionHandler | None = None) -> None:
        self._parts: list[str] = []
        self._active_tool_calls: dict[str, UnifiedToolCall] = {}
        self._permission_handler = permission_handler

    def reset(self) -> None:
        self._parts.clear()

    def collected(self) -> str:
        return "\n".join(self._parts)

    async def session_update(self, session_id, update, **kwargs) -> None:
        if isinstance(update, AgentMessageChunk):
            block = update.content
            if hasattr(block, "text"):
                self._parts.append(block.text)
        elif isinstance(update, ToolCallStart):
            self._active_tool_calls[update.tool_call_id] = UnifiedToolCall(start=update)
        elif isinstance(update, ToolCallUpdate):
            if update.status in {"completed", "failed"}:
                self._active_tool_calls.pop(update.tool_call_id, None)
            elif update.tool_call_id in self._active_tool_calls:
                self._active_tool_calls[update.tool_call_id].update(update)

    async def request_permission(self, options, session_id, tool_call, **kwargs):
        if self._permission_handler is None:
            raise NotImplementedError("No permission handler configured")
        return await self._permission_handler(options, tool_call)

    async def write_text_file(self, content, path, session_id, **kwargs) -> None:
        raise NotImplementedError("ACP file write is not supported")

    async def read_text_file(self, path, session_id, limit=None, line=None, **kwargs):
        raise NotImplementedError

    async def create_terminal(self, command, session_id, args=None, cwd=None, env=None, output_byte_limit=None, **kwargs):
        raise NotImplementedError

    async def terminal_output(self, session_id, terminal_id, **kwargs):
        raise NotImplementedError

    async def release_terminal(self, session_id, terminal_id, **kwargs) -> None:
        pass

    async def wait_for_terminal_exit(self, session_id, terminal_id, **kwargs):
        raise NotImplementedError

    async def kill_terminal(self, session_id, terminal_id, **kwargs) -> None:
        pass

    async def ext_method(self, method, params):
        raise NotImplementedError

    async def ext_notification(self, method, params) -> None:
        pass

    def on_connect(self, conn) -> None:
        pass


class AcpTransport(MagicModel, abstract=True):
    @abstractmethod
    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class StdioAcpTransport(AcpTransport):
    command: list[str]
    permission_mode: Literal["allow", "deny", "prompt"] = "allow"

    _client: AcpClient = PrivateAttr(default=None)  # type: ignore[assignment]
    _conn: Any | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)
    _prompt_task: asyncio.Task[None] | None = PrivateAttr(default=None)
    _pending_permission: asyncio.Future[RequestPermissionResponse] | None = PrivateAttr(default=None)
    _pending_permission_request: PermissionPrompt | None = PrivateAttr(default=None)
    _permission_event: asyncio.Event = PrivateAttr(default_factory=asyncio.Event)
    _current_session: Session | None = PrivateAttr(default=None)
    _resume_session: Session | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        self._client = AcpClient(permission_handler=self._handle_permission)

    async def _handle_permission(
        self, options: list[PermissionOption], tool_call: ToolCallUpdate
    ) -> RequestPermissionResponse:
        # 1. Resolve tool kind from active tool call tracking
        unified = self._client._active_tool_calls.get(tool_call.tool_call_id)
        acp_kind = unified.kind if unified else getattr(tool_call, "kind", None)
        kind = _map_tool_kind(acp_kind)
        title = (unified.title if unified else None) or getattr(tool_call, "title", None) or "Tool"

        # 2. Check session policy first (overrides permission_mode)
        if self._current_session is not None:
            policy = self._current_session.permissions.test(PermissionRequest(tool_kind=kind))
            if policy is True:
                allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
                return RequestPermissionResponse(
                    outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
                )
            elif policy is False:
                return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

        # 3. Fall through to permission_mode
        if self.permission_mode == "deny":
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
        if self.permission_mode == "allow":
            allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
            )

        # 4. prompt mode: await Future
        permission_id = f"perm-{tool_call.tool_call_id}"
        self._pending_permission_request = PermissionPrompt(
            permission_id=permission_id,
            title=title,
            kind=kind,
            options=options,
            tool_call=tool_call,
        )
        self._pending_permission = asyncio.get_running_loop().create_future()
        self._permission_event.set()
        return await self._pending_permission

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

    async def _ensure_connected(self) -> None:
        if self._conn is not None:
            return
        cmd, *args = self.command
        cm = spawn_agent_process(self._client, cmd, *args)
        conn, _ = await cm.__aenter__()
        self._cm = cm
        self._conn = conn
        await conn.initialize(protocol_version=1)

    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        await self._ensure_connected()
        assert self._conn is not None
        self._current_session = session

        if session.session_id is None:
            new_session = await self._conn.new_session(cwd=os.getcwd(), mcp_servers=[])
            session.session_id = new_session.session_id

        if self.permission_mode == "prompt":
            return await self._run_with_permissions(input, session)

        # allow/deny: simple direct call
        self._client.reset()
        await self._conn.prompt(session_id=session.session_id, prompt=[text_block(input)])
        return self._client.collected()

    async def _run_with_permissions(self, input: str, session: Session) -> str | PermissionPrompt:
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

        # Permission prompt pending
        event_waiter.cancel()
        prompt = self._pending_permission_request
        assert prompt is not None
        prompt._resolve = self._make_option_resolver()
        self._resume_session = session
        return prompt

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

- [ ] **Step 4: Run new transport tests**

Run: `uv run pytest tests/agents/acp/test_transport.py -v`
Expected: PASS (all existing + new tests)

- [ ] **Step 5: Run full suite for regressions**

Run: `uv run pytest -q`
Expected: PASS

- [ ] **Step 6: Run linters**

Run: `uv run ruff check smagentic/agents/acp/transport.py && uv run ruff format --check smagentic/agents/acp/transport.py && uv run ty check smagentic/agents/acp/transport.py`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add smagentic/agents/acp/transport.py tests/agents/acp/test_transport.py
git commit -m "feat: PermissionPrompt dataclass, policy-first permission handling, prompt mode with asyncio.wait"
```

---

### Task 4: AcpAgent Permission Propagation and Session Resume

**Files:**
- Modify: `smagentic/agents/agent.py`
- Modify: `smagentic/agents/acp/acp_agent.py`
- Modify: `tests/agents/acp/test_acp_agent.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/agents/acp/test_acp_agent.py`:

```python
from unittest.mock import MagicMock

import pytest
from acp.interfaces import PermissionOption, ToolCallUpdate

from smagentic.agents.acp.acp_agent import AcpAgent, PermissionRequestSignal
from smagentic.agents.acp.transport import AcpTransport, PermissionPrompt
from smagentic.agents.session import Session
from smagentic.tool import ToolKind


class _MockTransport(AcpTransport):
    def __init__(self, results: list):
        super().__init__()
        self._results = list(results)
        self._call_count = 0
        self._resume_session: Session | None = None

    async def run(self, input: str, session: Session):
        result = self._results[self._call_count]
        self._call_count += 1
        if session.session_id is None:
            session.session_id = "mock-session"
        if isinstance(result, PermissionPrompt):
            self._resume_session = session
        return result

    async def close(self) -> None:
        pass


def _make_prompt() -> PermissionPrompt:
    return PermissionPrompt(
        permission_id="perm-1",
        title="Bash",
        kind=ToolKind.Execute,
        options=[PermissionOption(kind="allow_once", name="allow once", option_id="opt-1")],
        tool_call=MagicMock(spec=ToolCallUpdate),
        _resolve=lambda opt: None,
    )


async def test_acp_agent_raises_permission_signal_on_prompt():
    transport = _MockTransport(results=[_make_prompt()])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    from smagentic.messages import UserMessage
    with pytest.raises(PermissionRequestSignal) as exc_info:
        await agent.call([UserMessage(message="do something")])

    assert exc_info.value.prompt.permission_id == "perm-1"


async def test_acp_agent_returns_text_normally():
    from smagentic.agents.acp.transport import _MockTransport  # reuse or duplicate
    transport = _MockTransport(results=["Done."])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    from smagentic.messages import UserMessage
    response, _ = await agent.call([UserMessage(message="hello")])
    assert "Done." in response.get_text()


async def test_acp_agent_create_session_default():
    transport = _MockTransport(results=[])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")
    session = agent.create_session()
    assert session.session_id is None
    assert session.messages_sent_count == 0


async def test_acp_agent_create_session_resumes():
    transport = _MockTransport(results=[])
    resumed = Session(session_id="sess-1", messages_sent_count=5)
    transport._resume_session = resumed
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    session = agent.create_session()
    assert session is resumed

    # Second call returns fresh session (resume consumed)
    session2 = agent.create_session()
    assert session2.session_id is None
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/agents/acp/test_acp_agent.py::test_acp_agent_raises_permission_signal_on_prompt -v`
Expected: FAIL

- [ ] **Step 3: Add Agent.create_session() base method**

In `smagentic/agents/agent.py`, add to the `Agent` class:

```python
    def create_session(self) -> Session:
        return Session()
```

- [ ] **Step 4: Implement PermissionRequestSignal and update AcpAgent**

In `smagentic/agents/acp/acp_agent.py`, add after imports:

```python
from smagentic.agents.acp.transport import AcpTransport, PermissionPrompt


class PermissionRequestSignal(Exception):
    """Raised by AcpAgent.call() when the transport returns a PermissionPrompt."""

    def __init__(self, prompt: PermissionPrompt) -> None:
        self.prompt = prompt
        super().__init__(f"Permission requested: {prompt.permission_id}")
```

Update `AcpAgent`:

```python
class AcpAgent(Agent):
    transport: AcpTransport

    @model_validator(mode="after")
    def _require_name(self) -> Self:
        if not self.name:
            raise ValueError("AcpAgent requires a non-empty 'name'")
        return self

    def create_session(self) -> Session:
        resume = getattr(self.transport, "_resume_session", None)
        if resume is not None:
            self.transport._resume_session = None  # type: ignore[union-attr]
            return resume
        return Session()

    async def close(self) -> None:
        await self.transport.close()

    async def call(
        self,
        messages: list[Message],
        *extra_tools: Tool,
        session: Session | None = None,
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        _session = session or Session()
        all_tools = list(extra_tools)
        tool_map = {t.name: t for t in all_tools}

        while True:
            prefix_parts = [p for p in [self.system_prompt, _build_tool_preamble(all_tools)] if p]
            prefix = "\n\n".join(prefix_parts)
            new_messages = messages[_session.messages_sent_count:]
            run_input = _format_messages(new_messages, prefix=prefix)

            try:
                result = await self.transport.run(run_input, _session)
            except Exception as exc:
                log.exception("ACP transport run failed")
                return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

            if isinstance(result, PermissionPrompt):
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

(This removes the previously added `permissions` parameter from `call()` since permissions are carried by the session.)

- [ ] **Step 5: Run tests**

Run: `uv run pytest tests/agents/acp/test_acp_agent.py -v`
Expected: PASS

- [ ] **Step 6: Run linters**

Run: `uv run ruff check smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py && uv run ruff format --check smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py && uv run ty check smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add smagentic/agents/agent.py smagentic/agents/acp/acp_agent.py tests/agents/acp/test_acp_agent.py
git commit -m "feat: AcpAgent raises PermissionRequestSignal and supports session resume via create_session()"
```

---

### Task 5: FSM Layer — State Return Type, process_step, AgentState

**Files:**
- Modify: `smagentic/workflows/fsm/states.py`
- Modify: `smagentic/workflows/fsm/agent_state.py`
- Modify: `smagentic/workflows/fsm/fsm.py`
- Modify: `tests/test_fsm.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_fsm.py`:

```python
from unittest.mock import MagicMock

import pytest
from acp.interfaces import PermissionOption, ToolCallUpdate

from smagentic.actions import Action, PermissionAction
from smagentic.agents.acp.acp_agent import PermissionRequestSignal
from smagentic.agents.acp.transport import PermissionPrompt
from smagentic.tool import ToolKind


def _make_prompt(permission_id: str = "perm-1") -> PermissionPrompt:
    return PermissionPrompt(
        permission_id=permission_id,
        title="Bash",
        kind=ToolKind.Execute,
        options=[PermissionOption(kind="allow_once", name="allow once", option_id="opt-1")],
        tool_call=MagicMock(spec=ToolCallUpdate),
        _resolve=lambda opt: None,
    )


async def test_agent_state_returns_permission_action_on_signal():
    """AgentState.execute() catches PermissionRequestSignal and returns PermissionAction."""
    prompt = _make_prompt()

    async def mock_call(messages, *tools, session=None):
        raise PermissionRequestSignal(prompt)

    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="test")
    agent.call = mock_call  # type: ignore[method-assign]

    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result, PermissionAction)
    assert result.permission_id == "perm-1"
    assert result.prompt == "Bash requests permission"
    assert len(result.options) == 1
    assert result.options[0]["option_id"] == "opt-1"


async def test_smw_process_step_passes_through_permission_action():
    """process_step() passes PermissionAction through directly."""
    prompt = _make_prompt()

    async def mock_call(messages, *tools, session=None):
        raise PermissionRequestSignal(prompt)

    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="test")
    agent.call = mock_call  # type: ignore[method-assign]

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
    assert action.permission_id == "perm-1"
    assert_magic_roundtrip(Action, action)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fsm.py::test_agent_state_returns_permission_action_on_signal -v`
Expected: FAIL

- [ ] **Step 3: Widen State.execute() return type**

In `smagentic/workflows/fsm/states.py`, add `Action` import and widen the signature:

```python
from smagentic.actions import Action


class State(NamedMagicModel, abstract=True):
    ...
    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        raise NotImplementedError
```

Update return type annotations on `TerminalState.execute`, `UserState.execute`, and `MethodState.execute` to match (implementations unchanged).

- [ ] **Step 4: Update AgentState.execute() to catch PermissionRequestSignal**

In `smagentic/workflows/fsm/agent_state.py`:

```python
from smagentic.actions import Action, PermissionAction
from smagentic.agents.acp.acp_agent import PermissionRequestSignal


class AgentState(State):
    MAX_HINTS: ClassVar[int] = 20

    agent: Agent
    state_prompt: str
    transitions: list[str]
    permissions: Permissions = Field(default_factory=Permissions)

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
        transition_tool = make_transition_tool(self.transitions)
        session = self.agent.create_session()
        session.permissions = self.permissions
        messages: list[Message] = [UserMessage(message=task.previous.message)]

        hints = 0

        while True:
            try:
                response, transition_calls = await self.agent.call(
                    messages, transition_tool, session=session
                )
            except PermissionRequestSignal as sig:
                prompt = sig.prompt
                action = PermissionAction(
                    task=task,
                    permission_id=prompt.permission_id,
                    prompt=f"{prompt.title} requests permission",
                    options=[
                        {"kind": o.kind, "name": o.name, "option_id": o.option_id}
                        for o in prompt.options
                    ],
                )
                action._resolve = prompt.resolve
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

Note: `session.permissions = self.permissions` sets the policy on the session after `create_session()` returns it (whether fresh or resumed).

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
Expected: PASS

- [ ] **Step 7: Run full suite**

Run: `uv run pytest -q`
Expected: PASS

- [ ] **Step 8: Run linters**

Run: `uv run ruff check smagentic/workflows/fsm/ && uv run ruff format --check smagentic/workflows/fsm/ && uv run ty check smagentic/workflows/fsm/`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add smagentic/workflows/fsm/states.py smagentic/workflows/fsm/agent_state.py smagentic/workflows/fsm/fsm.py tests/test_fsm.py
git commit -m "feat: FSM handles PermissionAction from AgentState through process_step"
```

---

### Task 6: Final Checks and Exports

**Files:**
- Verify: `smagentic/__init__.py`
- All test files

- [ ] **Step 1: Run complete test suite**

Run: `uv run pytest -v`
Expected: PASS

- [ ] **Step 2: Run full linter suite**

Run: `uv run ruff check . --fix && uv run ruff format . && uv run ty check .`
Expected: PASS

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

### Caller Usage Pattern

```python
runner = Runner()
async with runner.start(workflow):
    initial = workflow.process_initial_step(InitialTaskStep.create(workflow.name, message))
    future = await runner.submit(initial)
    while True:
        action = await future
        if isinstance(action, PermissionAction):
            # Present options to user, get chosen option_id (or None to deny)
            action.resolve(chosen_option_id)
            future = await runner.submit(action.task)  # re-submit same pending task
        elif isinstance(action, StopAction):
            break
```

### Permission Policy Configuration

```python
AgentState(
    agent=acp_agent,
    state_prompt="...",
    transitions=["done"],
    permissions=Permissions(permissions=[
        ReadPermission(allowed=True),        # auto-approve all reads
        ExecutePermission(allowed=False),    # auto-deny all executes
    ]),
)
```

With `permission_mode="prompt"`, any tool kind not covered by the policy will surface as a `PermissionAction`.

### Session Resume Flow

On re-entry after `PermissionAction.task` is re-submitted:
1. `AgentState.execute()` calls `agent.create_session()` → returns `_resume_session` (stored by transport when it returned the `PermissionPrompt`)
2. `session.permissions` is set to `self.permissions` (state policy)
3. `agent.call()` calls `transport.run()` which sees `_prompt_task` is still active → skips new prompt → waits for completion or next permission
4. Session's `messages_sent_count` ensures the resume call sends nothing new to the agent (transport ignores the empty input)

### Process Lifecycle (Future Enhancement)

If the process dies before the user responds: the Future is abandoned, the prompt task is gone. On next re-submission, `_prompt_task` is None so a new prompt is started. A future enhancement should add a per-process map of outstanding permissions so late user responses can either fulfil the new session's Future or be discarded gracefully.

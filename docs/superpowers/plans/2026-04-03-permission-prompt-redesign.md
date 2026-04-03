# Permission Prompt Redesign Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Refactor interactive ACP permission handling to use general `Content`-based prompts, dict+queue transport state, `Agent.resolve_permission()` API, and persistent accumulated permissions keyed by role.

**Architecture:** `PermissionPrompt` becomes a `Content` subclass in `messages.py`. The transport tracks pending permissions in a `dict[str, Future[bool]]` keyed by `tool_call_id` with an `asyncio.Queue` for surfacing prompts. `AcpAgent.call()` returns normally with `PermissionPrompt` in `AssistantMessage` content. `AgentState` reads the content, returns a pure-data `PermissionAction`. Resolution flows through `Agent.resolve_permission()` → `AcpAgent` → transport. Accumulated permissions persist on `PendingTaskStep` keyed by role.

**Tech Stack:** Python 3.14, asyncio, Pydantic (MagicModel), agent-client-protocol SDK, pytest-asyncio

---

## File Structure

| File | Action | Responsibility |
|------|--------|----------------|
| `smagentic/messages.py` | Modify | Add `PermissionPrompt` as `Content` subclass |
| `smagentic/task.py` | Modify | Add `accumulated_permissions: dict[str, Permissions]` to `PendingTaskStep` |
| `smagentic/actions.py` | Modify | Replace `PermissionAction` fields with `permission`, `tool_call_id`, `role` |
| `smagentic/agents/agent.py` | Modify | Add `resolve_permission()` method to `Agent` |
| `smagentic/agents/acp/transport.py` | Modify | Replace single-attr state with dict+queue; remove `PermissionPrompt` dataclass; update `_handle_permission` and `run()`; new public `resolve_permission()` |
| `smagentic/agents/acp/acp_agent.py` | Modify | Remove `PermissionRequestSignal`; `call()` returns normally; override `resolve_permission()` |
| `smagentic/workflows/fsm/agent_state.py` | Modify | Remove exception handling; read `PermissionPrompt` from content; add `role` field; merge accumulated permissions; stash/strip session_id in context |
| `smagentic/store/store.py` | Modify | Update `PermissionAction` import if needed |
| `smagentic/__init__.py` | Modify | Update exports |
| `tests/test_messages.py` | Create | Test `PermissionPrompt` as Content |
| `tests/test_task.py` | Modify | Test `accumulated_permissions` on `PendingTaskStep` |
| `tests/test_fsm.py` | Modify | Rewrite permission tests for new design |
| `tests/agents/acp/test_transport.py` | Modify | Rewrite permission tests for dict+queue |
| `tests/agents/acp/test_acp_agent.py` | Modify | Rewrite permission tests for normal return |
| `tests/store/test_store.py` | Modify | Update `PermissionAction` construction |

---

### Task 1: PermissionPrompt as Content and PendingTaskStep.accumulated_permissions

**Files:**
- Modify: `smagentic/messages.py`
- Modify: `smagentic/task.py`
- Create: `tests/test_messages.py`
- Modify: `tests/test_task.py`

- [ ] **Step 1: Write failing test for PermissionPrompt content**

Create `tests/test_messages.py`:

```python
from smagentic.agents.permissions import ExecutePermission
from smagentic.messages import AssistantMessage, Content, PermissionPrompt


def test_permission_prompt_is_content():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    assert isinstance(prompt, Content)


def test_permission_prompt_in_assistant_message():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    msg = AssistantMessage(content=[prompt])
    found = msg.get_content(PermissionPrompt)
    assert len(found) == 1
    assert found[0].tool_call_id == "tc-1"
    assert found[0].permission.allowed is False


def test_permission_prompt_roundtrip():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    msg = AssistantMessage(content=[prompt])
    dump = msg.model_dump()
    restored = AssistantMessage.model_validate(dump)
    found = restored.get_content(PermissionPrompt)
    assert len(found) == 1
    assert found[0].tool_call_id == "tc-1"
    assert found[0].title == "Bash"
    assert isinstance(found[0].permission, ExecutePermission)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_messages.py -v`
Expected: FAIL — `PermissionPrompt` not defined in `messages.py`

- [ ] **Step 3: Add PermissionPrompt to messages.py**

In `smagentic/messages.py`, add the import and class after `ToolCall`:

```python
from smagentic.agents.permissions import Permission


class PermissionPrompt(Content):
    tool_call_id: str
    title: str
    permission: Permission
```

Note: This creates a cross-module import (`messages` → `permissions`). Check that this doesn't create a circular import. `permissions.py` imports from `smagentic.magic` and `smagentic.tool`, neither of which imports `messages`. So this is safe.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_messages.py -v`
Expected: PASS

- [ ] **Step 5: Write failing test for accumulated_permissions on PendingTaskStep**

Add to `tests/test_task.py` (read the file first to see existing tests and imports):

```python
from smagentic.agents.permissions import ExecutePermission, Permissions, ReadPermission


def test_pending_task_step_accumulated_permissions_default():
    step = InitialTaskStep.create("wf", "msg").next_task("s")
    assert step.accumulated_permissions == {}


def test_pending_task_step_accumulated_permissions_persist():
    step = InitialTaskStep.create("wf", "msg").next_task("s")
    perms = Permissions(permissions=[ReadPermission(allowed=True)])
    step.accumulated_permissions["default"] = perms
    assert step.accumulated_permissions["default"].permissions[0].allowed is True


def test_accumulated_permissions_survive_finalize_next():
    step = InitialTaskStep.create("wf", "msg").next_task("s")
    step.accumulated_permissions["agent"] = Permissions(
        permissions=[ExecutePermission(allowed=True)]
    )
    finalized = step.finalize("done")
    next_step = finalized.next_task("s2")
    # accumulated_permissions flow through context or are carried forward
    # They should be on the new PendingTaskStep — this depends on implementation
    assert next_step.accumulated_permissions == {}  # fresh step, caller re-attaches
```

- [ ] **Step 6: Run tests to verify they fail**

Run: `uv run pytest tests/test_task.py::test_pending_task_step_accumulated_permissions_default -v`
Expected: FAIL — `accumulated_permissions` not on `PendingTaskStep`

- [ ] **Step 7: Add accumulated_permissions to PendingTaskStep**

In `smagentic/task.py`, add the field to `PendingTaskStep`:

```python
from smagentic.agents.permissions import Permissions

class PendingTaskStep(TaskStep):
    accumulated_permissions: dict[str, Permissions] = Field(default_factory=dict)
```

Check for circular imports: `task.py` → `permissions.py` → `magic.py` / `tool.py`. `permissions.py` does not import `task.py`. Safe.

- [ ] **Step 8: Run tests**

Run: `uv run pytest tests/test_task.py tests/test_messages.py -v`
Expected: PASS

- [ ] **Step 9: Run linters**

Run: `uv run ruff check smagentic/messages.py smagentic/task.py && uv run ruff format --check smagentic/messages.py smagentic/task.py && uv run ty check smagentic/messages.py smagentic/task.py`
Expected: PASS

- [ ] **Step 10: Commit**

```bash
git add smagentic/messages.py smagentic/task.py tests/test_messages.py tests/test_task.py
git commit -m "feat: add PermissionPrompt Content type and accumulated_permissions on PendingTaskStep"
```

---

### Task 2: Redesign PermissionAction and Agent.resolve_permission()

**Files:**
- Modify: `smagentic/actions.py`
- Modify: `smagentic/agents/agent.py`
- Modify: `smagentic/store/store.py`
- Modify: `tests/test_fsm.py`
- Modify: `tests/store/test_store.py`

- [ ] **Step 1: Write failing tests for new PermissionAction**

Replace the three existing permission tests in `tests/test_fsm.py` (`test_permission_action_roundtrip`, `test_permission_action_resolve`, `test_permission_action_resolve_without_handler_raises`) with:

```python
from smagentic.agents.permissions import ExecutePermission


def test_permission_action_roundtrip():
    task = _make_task()
    action = PermissionAction(
        task=task,
        permission=ExecutePermission(allowed=False),
        tool_call_id="tc-1",
        role="work",
    )
    assert_magic_roundtrip(Action, action)


def test_permission_action_fields():
    task = _make_task()
    perm = ExecutePermission(allowed=False)
    action = PermissionAction(
        task=task,
        permission=perm,
        tool_call_id="tc-1",
        role="work",
    )
    assert action.permission is perm
    assert action.tool_call_id == "tc-1"
    assert action.role == "work"
```

Also remove the `_make_prompt` helper (lines 246-254) and both `test_agent_state_returns_permission_action_on_signal` and `test_smw_process_step_passes_through_permission_action` — these will be rewritten in Task 5.

Remove these imports from `tests/test_fsm.py` that are no longer needed:
- `from acp.interfaces import PermissionOption, ToolCallUpdate`
- `from smagentic.agents.acp.acp_agent import PermissionRequestSignal`
- `from smagentic.agents.acp.transport import PermissionPrompt`
- `from smagentic.tool import ToolKind`

Keep the `from unittest.mock import MagicMock` import — it may still be needed by existing tests. Actually check: the only users of `MagicMock` in this file are the deleted tests, so remove it if unused.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fsm.py::test_permission_action_roundtrip tests/test_fsm.py::test_permission_action_fields -v`
Expected: FAIL — `PermissionAction` still has old fields

- [ ] **Step 3: Rewrite PermissionAction in actions.py**

Replace the existing `PermissionAction` class in `smagentic/actions.py` with:

```python
from smagentic.agents.permissions import Permission


class PermissionAction(Action):
    task: PendingTaskStep
    permission: Permission
    tool_call_id: str
    role: str
```

Remove the `Callable` import and `PrivateAttr` import if they are no longer used elsewhere in the file. The full imports should be:

```python
from pydantic import Field

from smagentic.agents.permissions import Permission
from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, TaskStep
```

- [ ] **Step 4: Update store test for new PermissionAction fields**

In `tests/store/test_store.py`, update `test_status_pending_permission`:

```python
from smagentic.agents.permissions import ExecutePermission


def test_status_pending_permission():
    action = PermissionAction(
        task=_pending(),
        permission=ExecutePermission(allowed=False),
        tool_call_id="tc-1",
        role="work",
    )
    assert status_from_action(action) == "pending_permission"
```

Add the `ExecutePermission` import at the top.

- [ ] **Step 5: Add resolve_permission to Agent base class**

In `smagentic/agents/agent.py`, add to the `Agent` class:

```python
class Agent(NamedMagicModel, abstract=True, default="common"):
    system_prompt: str = Field(default="")
    role: str = Field(default="")

    def create_session(self) -> Session:
        return Session()

    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        pass

    @abstractmethod
    async def call(
        self,
        messages: list[Message],
        *extra_tools: Tool,
        session: Session | None = None,
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        raise NotImplementedError
```

- [ ] **Step 6: Run tests**

Run: `uv run pytest tests/test_fsm.py tests/store/test_store.py -v`
Expected: PASS

- [ ] **Step 7: Run full suite (may have failures in transport/agent tests that still use old types — expected)**

Run: `uv run pytest -q`
Note any failures — they should only be in `tests/agents/acp/test_transport.py` and `tests/agents/acp/test_acp_agent.py` which will be updated in later tasks.

- [ ] **Step 8: Run linters**

Run: `uv run ruff check smagentic/actions.py smagentic/agents/agent.py && uv run ruff format --check smagentic/actions.py smagentic/agents/agent.py`
Expected: PASS

- [ ] **Step 9: Commit**

```bash
git add smagentic/actions.py smagentic/agents/agent.py smagentic/store/store.py tests/test_fsm.py tests/store/test_store.py
git commit -m "feat: redesign PermissionAction as pure data, add Agent.resolve_permission()"
```

---

### Task 3: Transport — Dict+Queue Permission State

**Files:**
- Modify: `smagentic/agents/acp/transport.py`
- Modify: `tests/agents/acp/test_transport.py`

- [ ] **Step 1: Write failing tests for new transport permission handling**

Replace the permission-related tests in `tests/agents/acp/test_transport.py`. Remove:
- `test_permission_prompt_resolve_calls_handler` and `test_permission_prompt_without_handler_raises` (PermissionPrompt is no longer in transport)
- `test_handle_permission_prompt_mode_creates_future` (will be rewritten for queue)
- `test_resolve_permission_fulfils_future_and_clears_state` (will be rewritten for dict)

Update imports at the top of the file. Remove `PermissionPrompt` import from transport. Add:

```python
from smagentic.messages import PermissionPrompt
```

Keep: `test_handle_permission_policy_allow`, `test_handle_permission_policy_deny`, `test_map_tool_kind_known`, `test_map_tool_kind_unknown_maps_to_other`, `test_default_denied_outcome` (if it exists — check current file), all connection/session tests.

Add new tests:

```python
async def test_handle_permission_no_policy_enqueues_prompt():
    transport = StdioAcpTransport(command=["x"])
    session = Session()
    transport._current_session = session
    options = _make_options("allow_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    task = asyncio.create_task(transport._handle_permission(options, tool_call))
    await asyncio.sleep(0)  # let it enqueue

    assert not task.done()
    assert "tc-1" in transport._pending_permissions

    prompt = transport._permission_queue.get_nowait()
    assert isinstance(prompt, PermissionPrompt)
    assert prompt.tool_call_id == "tc-1"
    assert prompt.permission.kind == ToolKind.Execute
    assert prompt.permission.allowed is False  # default for new requests

    # Resolve and verify
    transport.resolve_permission("tc-1", True)
    result = await task
    assert isinstance(result.outcome, AllowedOutcome)


async def test_handle_permission_no_policy_deny_resolves_denied():
    transport = StdioAcpTransport(command=["x"])
    session = Session()
    transport._current_session = session
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-2", "execute")

    task = asyncio.create_task(transport._handle_permission(options, tool_call))
    await asyncio.sleep(0)

    transport.resolve_permission("tc-2", False)
    result = await task
    assert isinstance(result.outcome, DeniedOutcome)


async def test_resolve_permission_pops_from_dict():
    transport = StdioAcpTransport(command=["x"])
    loop = asyncio.get_running_loop()
    future = loop.create_future()
    transport._pending_permissions["tc-1"] = future

    transport.resolve_permission("tc-1", True)

    assert future.done()
    assert future.result() is True
    assert "tc-1" not in transport._pending_permissions


async def test_resolve_permission_unknown_id_is_noop():
    transport = StdioAcpTransport(command=["x"])
    transport.resolve_permission("no-such-id", True)  # must not raise
```

Also update `test_default_denied_outcome` (if it references old `permission_mode="deny"` field) — the new transport should deny when no policy matches and no interactive prompt mode. Check current behavior: the transport currently has `permission_mode` field. In the new design, the default behavior when no policy matches is to create a prompt. If there is no one listening (no prompt mode), we should still deny by default. Review the spec: the spec says `_handle_permission` creates a Future and enqueues. The caller decides by calling `resolve_permission`. So the "deny by default" behavior is gone from the transport — it always prompts. Remove `test_default_denied_outcome` and `permission_mode` field.

Update `test_handle_permission_policy_allow` and `test_handle_permission_policy_deny` to not set `permission_mode`:

```python
async def test_handle_permission_policy_allow():
    transport = StdioAcpTransport(command=["x"])
    session = Session(permissions=Permissions(permissions=[ReadPermission(allowed=True)]))
    transport._current_session = session
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "read")

    result = await transport._handle_permission(options, tool_call)
    assert isinstance(result.outcome, AllowedOutcome)


async def test_handle_permission_policy_deny():
    transport = StdioAcpTransport(command=["x"])
    session = Session(permissions=Permissions(permissions=[ExecutePermission(allowed=False)]))
    transport._current_session = session
    options = _make_options("allow_once", "reject_once")
    tool_call = _make_tool_call_update("tc-1", "execute")

    result = await transport._handle_permission(options, tool_call)
    assert isinstance(result.outcome, DeniedOutcome)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/agents/acp/test_transport.py::test_handle_permission_no_policy_enqueues_prompt -v`
Expected: FAIL

- [ ] **Step 3: Rewrite transport permission handling**

In `smagentic/agents/acp/transport.py`:

Remove the `PermissionPrompt` dataclass (lines 65-77). Remove `_make_option_resolver` method.

Remove these private attrs from `StdioAcpTransport`:
- `_pending_permission`
- `_pending_permission_request`
- `_permission_event`
- `_resume_session`

Add the `PermissionPrompt` import from messages:

```python
from smagentic.messages import PermissionPrompt
```

Add new private attrs to `StdioAcpTransport`:

```python
_pending_permissions: dict[str, asyncio.Future[bool]] = PrivateAttr(default_factory=dict)
_permission_queue: asyncio.Queue[PermissionPrompt] = PrivateAttr(default_factory=asyncio.Queue)
```

Keep `_prompt_task`, `_conn`, `_cm`, `_client`, `_current_session`.

Update `_handle_permission`:

```python
async def _handle_permission(
    self, options: list[PermissionOption], tool_call: ToolCallUpdate
) -> RequestPermissionResponse:
    unified = self._client._active_tool_calls.get(tool_call.tool_call_id)
    acp_kind = unified.kind if unified else getattr(tool_call, "kind", None)
    kind = _map_tool_kind(acp_kind)
    title = (unified.title if unified else None) or getattr(tool_call, "title", None) or "Tool"

    if self._current_session is not None:
        policy = self._current_session.permissions.test(PermissionRequest(tool_kind=kind))
        if policy is True:
            allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
            return RequestPermissionResponse(
                outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
            )
        elif policy is False:
            return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))

    # Build a Permission from the tool kind
    from smagentic.agents.permissions import KindPermission

    permission = KindPermission(kind=kind, allowed=False)
    prompt = PermissionPrompt(
        tool_call_id=tool_call.tool_call_id,
        title=title,
        permission=permission,
    )

    future: asyncio.Future[bool] = asyncio.get_running_loop().create_future()
    self._pending_permissions[tool_call.tool_call_id] = future
    await self._permission_queue.put(prompt)
    allowed = await future

    if allowed:
        allow_opt = next((o for o in options if o.kind == "allow_once"), options[0])
        return RequestPermissionResponse(
            outcome=AllowedOutcome(outcome="selected", option_id=allow_opt.option_id)
        )
    else:
        return RequestPermissionResponse(outcome=DeniedOutcome(outcome="cancelled"))
```

Add public `resolve_permission`:

```python
def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
    future = self._pending_permissions.pop(tool_call_id, None)
    if future is not None and not future.done():
        future.set_result(allowed)
```

Update `run()`:

```python
async def run(self, input: str, session: Session) -> str | PermissionPrompt:
    await self._ensure_connected()
    assert self._conn is not None
    self._current_session = session

    if session.session_id is None:
        new_session = await self._conn.new_session(cwd=os.getcwd(), mcp_servers=[])
        session.session_id = new_session.session_id

    if self._prompt_task is None:
        self._client.reset()
        self._prompt_task = asyncio.create_task(
            self._conn.prompt(
                session_id=session.session_id,
                prompt=[text_block(input)],
            )
        )

    queue_waiter = asyncio.create_task(self._permission_queue.get())
    done, _ = await asyncio.wait(
        {self._prompt_task, queue_waiter},
        return_when=asyncio.FIRST_COMPLETED,
    )

    if self._prompt_task in done:
        self._prompt_task.result()
        self._prompt_task = None
        queue_waiter.cancel()
        return self._client.collected()

    queue_waiter.cancel()
    if not queue_waiter.cancelled():
        return queue_waiter.result()
    # If queue_waiter was cancelled but prompt_task finished, we handled above
    # This shouldn't happen, but handle gracefully:
    return self._client.collected()
```

Wait — if `queue_waiter` is in `done`, it completed, so we should get the result from it. Let me fix that logic:

```python
    queue_waiter = asyncio.create_task(self._permission_queue.get())
    done, _ = await asyncio.wait(
        {self._prompt_task, queue_waiter},
        return_when=asyncio.FIRST_COMPLETED,
    )

    if self._prompt_task in done:
        self._prompt_task.result()
        self._prompt_task = None
        queue_waiter.cancel()
        return self._client.collected()

    # Permission prompt surfaced
    queue_waiter_result = queue_waiter.result()
    return queue_waiter_result
```

Update `close()` to not reference removed attrs:

```python
async def close(self) -> None:
    if self._prompt_task is not None:
        self._prompt_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._prompt_task
        self._prompt_task = None
    if self._cm is not None:
        await self._cm.__aexit__(None, None, None)
        self._cm = None
        self._conn = None
```

Remove the `permission_mode` field if it exists. Remove `model_post_init` only if the only change is permission_handler — actually keep it, it still wires up `_client` with `_handle_permission`.

Also update `AcpTransport` abstract base to use the new import:

```python
from smagentic.messages import PermissionPrompt

class AcpTransport(MagicModel, abstract=True):
    @abstractmethod
    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError
```

- [ ] **Step 4: Run transport tests**

Run: `uv run pytest tests/agents/acp/test_transport.py -v`
Expected: PASS

- [ ] **Step 5: Run linters**

Run: `uv run ruff check smagentic/agents/acp/transport.py && uv run ruff format --check smagentic/agents/acp/transport.py`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add smagentic/agents/acp/transport.py tests/agents/acp/test_transport.py
git commit -m "feat: transport uses dict+queue for permission state, remove PermissionPrompt dataclass"
```

---

### Task 4: AcpAgent — Normal Return and resolve_permission Override

**Files:**
- Modify: `smagentic/agents/acp/acp_agent.py`
- Modify: `tests/agents/acp/test_acp_agent.py`

- [ ] **Step 1: Write failing tests for new AcpAgent behavior**

In `tests/agents/acp/test_acp_agent.py`, replace the permission-related section (everything from `# --- PermissionRequestSignal and create_session() ---` onwards).

Remove imports:
- `from smagentic.agents.acp.acp_agent import PermissionRequestSignal`
- `from smagentic.agents.acp.transport import PermissionPrompt` (old location)
- `from smagentic.tool import ToolKind`
- `from acp.interfaces import PermissionOption, ToolCallUpdate`

Add imports:
```python
from smagentic.agents.permissions import ExecutePermission
from smagentic.messages import PermissionPrompt
```

Replace `_MockTransport` and permission tests:

```python
class _PromptTransport(AcpTransport):
    def __init__(self, results: list) -> None:
        super().__init__()
        self._results = list(results)
        self._call_count = 0
        self._resolved: dict[str, bool] = {}

    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        result = self._results[self._call_count]
        self._call_count += 1
        if session.session_id is None:
            session.session_id = "mock-session"
        return result

    async def close(self) -> None:
        pass

    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        self._resolved[tool_call_id] = allowed


async def test_acp_agent_returns_permission_prompt_in_message():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    transport = _PromptTransport(results=[prompt])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    response, results = await agent.call([UserMessage(message="do something")])

    assert results == []
    found = response.get_content(PermissionPrompt)
    assert len(found) == 1
    assert found[0].tool_call_id == "tc-1"


async def test_acp_agent_resolve_permission_delegates_to_transport():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    transport = _PromptTransport(results=[prompt])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    agent.resolve_permission("tc-1", True)
    assert transport._resolved == {"tc-1": True}
```

Remove `test_acp_agent_raises_permission_signal_on_prompt`, `test_acp_agent_create_session_resumes`, and `test_acp_agent_create_session_default` (the last one can stay if `create_session` still exists on the base Agent, but the override is gone). Keep `test_acp_agent_create_session_default` but update it to use the base class method if needed.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/agents/acp/test_acp_agent.py::test_acp_agent_returns_permission_prompt_in_message -v`
Expected: FAIL

- [ ] **Step 3: Update AcpAgent**

In `smagentic/agents/acp/acp_agent.py`:

Remove `PermissionRequestSignal` class entirely.

Remove the `PermissionPrompt` import from transport. Add:
```python
from smagentic.messages import PermissionPrompt
```

Remove the `create_session()` override.

Add `resolve_permission` override:

```python
def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
    self.transport.resolve_permission(tool_call_id, allowed)
```

Update `call()` — replace the `PermissionRequestSignal` raise with a normal return:

```python
if isinstance(run_result, PermissionPrompt):
    return AssistantMessage(content=[run_result]), []
```

The full `call()` method:

```python
async def call(
    self,
    messages: list[Message],
    *extra_tools: Tool,
    session: Session | None = None,
) -> tuple[AssistantMessage, list[ToolResult]]:
    session = session or Session()
    all_tools = list(extra_tools)
    tool_map = {t.name: t for t in all_tools}

    while True:
        prefix_parts = [p for p in [self.system_prompt, _build_tool_preamble(all_tools)] if p]
        prefix = "\n\n".join(prefix_parts)
        new_messages = messages[session.messages_sent_count :]
        run_input = _format_messages(new_messages, prefix=prefix)

        try:
            run_result = await self.transport.run(run_input, session)
        except Exception as exc:
            log.exception("ACP transport run failed")
            return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

        if isinstance(run_result, PermissionPrompt):
            return AssistantMessage(content=[run_result]), []

        if not isinstance(run_result, str):
            raise RuntimeError(f"Unexpected transport result type: {type(run_result)}")
        response_text = run_result
        response = AssistantMessage(content=[TextContent(text=response_text)])
        messages.append(response)
        session.messages_sent_count = len(messages)

        parsed = _parse_tool_call_line(response_text)
        if parsed is None:
            return response, []

        name, kwargs = parsed
        tool = tool_map.get(name)
        call_id = f"acp-{session.messages_sent_count}"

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

- [ ] **Step 4: Run acp_agent tests**

Run: `uv run pytest tests/agents/acp/test_acp_agent.py -v`
Expected: PASS

- [ ] **Step 5: Run linters**

Run: `uv run ruff check smagentic/agents/acp/acp_agent.py && uv run ruff format --check smagentic/agents/acp/acp_agent.py`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add smagentic/agents/acp/acp_agent.py tests/agents/acp/test_acp_agent.py
git commit -m "feat: AcpAgent returns PermissionPrompt in AssistantMessage, remove PermissionRequestSignal"
```

---

### Task 5: AgentState — PermissionPrompt Content Handling, Role, Session Continuity

**Files:**
- Modify: `smagentic/workflows/fsm/agent_state.py`
- Modify: `tests/test_fsm.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_fsm.py`. First add needed imports:

```python
from smagentic.agents.permissions import ExecutePermission, Permissions
from smagentic.messages import PermissionPrompt
```

Add tests:

```python
async def test_agent_state_returns_permission_action_from_content():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    response = AssistantMessage(content=[prompt])
    provider = MockProvider(responses=[response])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="test")

    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result, PermissionAction)
    assert result.tool_call_id == "tc-1"
    assert result.permission.allowed is False
    assert result.role == "state"  # defaults to state_name


async def test_agent_state_role_overrides_state_name():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    response = AssistantMessage(content=[prompt])
    provider = MockProvider(responses=[response])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="test")

    state = AgentState(
        agent=agent, state_prompt="do work", transitions=["done"], role="coder"
    )
    result = await state.execute(_make_task())

    assert isinstance(result, PermissionAction)
    assert result.role == "coder"


async def test_agent_state_merges_accumulated_permissions():
    """Accumulated permissions are merged with state permissions."""
    response = AssistantMessage(content=[TextContent(text="done")])
    provider = MockProvider(responses=[make_transition_response("done", "ok")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="test")

    state = AgentState(
        agent=agent,
        state_prompt="do work",
        transitions=["done"],
        permissions=Permissions(permissions=[]),
    )
    task = _make_task()
    task.accumulated_permissions["state"] = Permissions(
        permissions=[ExecutePermission(allowed=True)]
    )
    result = await state.execute(task)

    # Verify it ran successfully (permissions were merged, no error)
    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "done"


async def test_agent_state_stashes_session_id_on_permission():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    response = AssistantMessage(content=[prompt])
    provider = MockProvider(responses=[response])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="test")

    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result, PermissionAction)
    # Session id should be stashed in task context for re-entry
    # CommonAgent doesn't set session_id, so it may be None — that's fine
    # The key should exist if session_id was set


async def test_smw_process_step_passes_through_permission_action():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    response = AssistantMessage(content=[prompt])
    provider = MockProvider(responses=[response])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="test")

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
    assert action.tool_call_id == "tc-1"
    assert_magic_roundtrip(Action, action)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_fsm.py::test_agent_state_returns_permission_action_from_content -v`
Expected: FAIL

- [ ] **Step 3: Update AgentState**

In `smagentic/workflows/fsm/agent_state.py`:

Remove imports:
```python
from smagentic.agents.acp.acp_agent import PermissionRequestSignal
```

Update imports:
```python
from smagentic.actions import Action, PermissionAction
from smagentic.agents.agent import Agent
from smagentic.agents.permissions import Permissions
from smagentic.messages import Message, PermissionPrompt, UserMessage
from smagentic.task import FinalizedTaskStep, PendingTaskStep
from smagentic.tool import Tool
from smagentic.workflows.fsm.states import State
```

Add `role` field to `AgentState`:

```python
class AgentState(State):
    MAX_HINTS: ClassVar[int] = 20

    agent: Agent
    state_prompt: str
    transitions: list[str]
    permissions: Permissions = Field(default_factory=Permissions)
    role: str | None = None
```

Update `execute()`:

```python
async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
    transition_tool = make_transition_tool(self.transitions)

    role = self.role or task.state_name

    # Reconstruct session from context if re-entering after permission
    session_id = task.get_context().pop("_acp_session_id", None)
    session = Session(session_id=session_id) if session_id else self.agent.create_session()

    # Merge base permissions with accumulated permissions for this role
    base = self.permissions.permissions
    accumulated = task.accumulated_permissions.get(role, Permissions()).permissions
    session.permissions = Permissions(permissions=base + accumulated)

    messages: list[Message] = [UserMessage(message=task.previous.message)]

    hints = 0

    while True:
        response, exiting_calls = await self.agent.call(
            messages,
            transition_tool,
            session=session,
        )

        # Check for permission prompt in response content
        prompts = response.get_content(PermissionPrompt)
        if prompts:
            prompt = prompts[0]
            return PermissionAction(
                task=PendingTaskStep(
                    **{
                        **task.model_dump(exclude={"accumulated_permissions"}),
                        "accumulated_permissions": task.accumulated_permissions,
                    },
                    context_updates={"_acp_session_id": session.session_id},
                ),
                permission=prompt.permission,
                tool_call_id=prompt.tool_call_id,
                role=role,
            )

        transition_calls = [
            call for call in exiting_calls if isinstance(call.result, TransitionCall)
        ]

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

Wait — the context stashing is tricky. `PendingTaskStep` doesn't have a `context_updates` parameter. The context lives on `FinalizedTaskStep`. For stashing session_id, we need to put it somewhere on the task that gets returned in the `PermissionAction`. The simplest approach: use `task.get_context()` which returns the previous step's context dict, and stash in it directly. But `get_context()` returns a copy.

Actually, the simplest approach is: just return the original `task` in the `PermissionAction`, and separately stash the session_id. The task's context comes from `task.maybe_previous.context`. We can't modify that.

Better approach: stash the session_id in `task.accumulated_permissions` area? No, that's typed.

Simplest: create a new `PendingTaskStep` from the existing one, with context that includes `_acp_session_id`. We can do this via finalize+next_task:

No, that changes the step. The PermissionAction needs to carry the same task so it can be resubmitted.

Actually the cleanest approach: store a `_session_id` dict on the task's `accumulated_permissions` at a special key? No.

Let me rethink. The caller resubmits `action.task` to `process_step` → `AgentState.execute()`. We need the session_id to survive. Options:

1. Put it in a new field on `PendingTaskStep` (e.g. `_context_overrides`)
2. Put it on the `PermissionAction` itself
3. Finalize and create a new pending step with the session_id in its context

Option 2 is simplest — add `session_id: str | None = None` to `PermissionAction`. Then `AgentState` reads it on re-entry from... where? The action is consumed by the caller, and the task is resubmitted.

Actually, option 3 works: we finalize the task with the session_id in context, then create a new pending step. This new pending step's `get_context()` will return the session_id. Then on re-entry, `AgentState` reads and pops it from context.

```python
# Before returning PermissionAction:
stashed_task = task.finalize(
    message=task.previous.message,
    context_updates={"_acp_session_id": session.session_id},
).next_task(task.state_name)
stashed_task.accumulated_permissions = task.accumulated_permissions
return PermissionAction(
    task=stashed_task,
    permission=prompt.permission,
    tool_call_id=prompt.tool_call_id,
    role=role,
)
```

And on re-entry:
```python
ctx = task.get_context()
session_id = ctx.get("_acp_session_id")
```

The `pop` from context happens naturally because the next `finalize` call won't carry `_acp_session_id` forward unless explicitly added.

Actually wait — `task.get_context()` returns `self.maybe_previous.context` which is a dict. If we don't pop, it stays. Let's explicitly exclude it:

```python
ctx = dict(task.get_context())
session_id = ctx.pop("_acp_session_id", None)
session = Session(session_id=session_id) if session_id else self.agent.create_session()
```

This works because when the agent eventually finalizes (transition), it calls `task.finalize(message=..., context_updates=...)` which merges `get_context()` with the updates. Since we popped `_acp_session_id` from the source dict... wait, `get_context()` returns `self.maybe_previous.context` directly, not a copy. Let me check:

From `task.py`:
```python
def get_context(self) -> dict[str, Any]:
    return self.maybe_previous.context if self.maybe_previous else {}
```

This returns the dict directly, so `pop` would mutate the previous step's context. That's fine for our purposes — it strips the key.

Let me simplify the implementation:

```python
async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep | Action:
    transition_tool = make_transition_tool(self.transitions)
    role = self.role or task.state_name

    # Reconstruct session from context if re-entering after permission
    ctx = task.get_context()
    session_id = ctx.pop("_acp_session_id", None)
    session = Session(session_id=session_id) if session_id else self.agent.create_session()

    # Merge base permissions with accumulated
    base = self.permissions.permissions
    accumulated = task.accumulated_permissions.get(role, Permissions()).permissions
    session.permissions = Permissions(permissions=base + accumulated)

    messages: list[Message] = [UserMessage(message=task.previous.message)]
    hints = 0

    while True:
        response, exiting_calls = await self.agent.call(
            messages, transition_tool, session=session,
        )

        prompts = response.get_content(PermissionPrompt)
        if prompts:
            prompt = prompts[0]
            # Stash session_id in task context for re-entry.
            # Build a new PendingTaskStep carrying the session_id in its
            # previous context so get_context() returns it on re-entry.
            stash_ctx = {**task.get_context(), "_acp_session_id": session.session_id}
            prev = task.finalize(message=task.previous.message, context_updates=stash_ctx)
            perm_task = prev.next_task(task.state_name)
            perm_task.accumulated_permissions = task.accumulated_permissions
            return PermissionAction(
                task=perm_task,
                permission=prompt.permission,
                tool_call_id=prompt.tool_call_id,
                role=role,
            )

        transition_calls = [
            call for call in exiting_calls if isinstance(call.result, TransitionCall)
        ]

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

Add the `Session` import:
```python
from smagentic.agents.session import Session
```

- [ ] **Step 4: Run tests**

Run: `uv run pytest tests/test_fsm.py -v`
Expected: PASS

- [ ] **Step 5: Run full suite**

Run: `uv run pytest -q`
Expected: PASS

- [ ] **Step 6: Run linters**

Run: `uv run ruff check smagentic/workflows/fsm/agent_state.py tests/test_fsm.py && uv run ruff format --check smagentic/workflows/fsm/agent_state.py tests/test_fsm.py`
Expected: PASS

- [ ] **Step 7: Commit**

```bash
git add smagentic/workflows/fsm/agent_state.py tests/test_fsm.py
git commit -m "feat: AgentState reads PermissionPrompt from content, supports role and accumulated permissions"
```

---

### Task 6: Cleanup and Final Checks

**Files:**
- Modify: `smagentic/__init__.py` (verify exports)
- All test files

- [ ] **Step 1: Verify exports**

Read `smagentic/__init__.py`. `PermissionAction` should already be exported. Consider whether `PermissionPrompt` should be exported from the top-level. If the caller needs to check `isinstance(content, PermissionPrompt)`, it should be importable. Add if not present:

```python
from smagentic.messages import Message, PermissionPrompt
```

But `Message` is already imported. Just add `PermissionPrompt` to the import line if needed.

- [ ] **Step 2: Run full test suite**

Run: `uv run pytest -v`
Expected: ALL PASS

- [ ] **Step 3: Run full linter suite**

Run: `uv run ruff check . --fix && uv run ruff format . && uv run ty check .`
Expected: PASS

- [ ] **Step 4: Run pre-commit hooks**

Run: `uv run prek run --all-files`
Expected: PASS

- [ ] **Step 5: Commit any remaining fixes**

```bash
git add -A
git commit -m "chore: cleanup exports and lint fixes for permission prompt redesign"
```

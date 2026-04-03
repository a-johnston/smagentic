# Permission Prompt Redesign

Refactor the interactive ACP permission handling to remove ACP-specific types from the message/action layers, eliminate fragile single-attr transport state, and make permission prompts a general `Content` type that flows through the standard `AssistantMessage` return path.

## Motivation

The current implementation has several problems:

1. **ACP types leak** — `PermissionPrompt` lives in `transport.py`, carries `PermissionOption` and `ToolCallUpdate` (ACP SDK types). Any agent transport should be able to surface permissions.
2. **Unnecessary exception** — `PermissionRequestSignal` is raised from `AcpAgent.call()` and caught in `AgentState.execute()`. The tricky async control flow is already handled by the time `call()` has the result; there's no reason to use an exception.
3. **Fragile transport state** — `_resume_session`, `_pending_permission`, `_pending_permission_request` are single private attrs. If the transport is shared across workflows (e.g. agent defined top-level in a config), these get clobbered.
4. **`_resolve` callbacks thread through layers** — from transport internals through `PermissionPrompt` through `PermissionAction`. The Content and Action layers should be pure data.
5. **Permission decisions are ephemeral** — when a user approves a permission, the decision is lost. The same tool kind re-prompts on every invocation.

## Design

### PermissionPrompt as Content

`PermissionPrompt` moves to `messages.py` as a `Content` subclass. Pure data, fully serializable, no callbacks, no ACP types.

```python
class PermissionPrompt(Content):
    tool_call_id: str
    title: str
    permission: Permission
```

- `tool_call_id` — key for resolving the pending future on the transport
- `title` — human-readable label from the agent (e.g. "Bash", "Edit file")
- `permission` — a concrete `Permission` instance (e.g. `ExecutePermission(allowed=False)`) translated from the ACP tool call by the transport

The transport translates all ACP-specific types (`ToolCallUpdate`, `PermissionOption`, `ToolKind`) into general types. Nothing ACP-specific leaks past the transport boundary.

### Transport Permission Management

Replace single-attr state with a dict + queue:

```python
class StdioAcpTransport(AcpTransport):
    _pending_permissions: dict[str, asyncio.Future[bool]]  # keyed by tool_call_id
    _permission_queue: asyncio.Queue[PermissionPrompt]
```

**`_handle_permission` flow** (called by ACP SDK inside the running prompt task):

1. Use `UnifiedToolCall` to get kind/title from the ACP tool call. Translate to a concrete `Permission` via `_map_tool_kind`.
2. Check `session.permissions.test(PermissionRequest(tool_kind=kind))` — if policy matches, auto-approve/deny immediately (returns `AllowedOutcome` or `DeniedOutcome`).
3. If no policy match: create `Future[bool]`, register in `_pending_permissions[tool_call_id]`, build `PermissionPrompt`, put on `_permission_queue`, `await` the Future.
4. When Future resolves: `True` → select best `allow_once`/`allow_always` option from the ACP options list → `AllowedOutcome`; `False` → `DeniedOutcome`. The ACP option mapping stays entirely inside the transport.

**`run()` flow:**

- Same `asyncio.wait` race between `_prompt_task` and a `_permission_queue.get()` wrapper task.
- If prompt task completes first: return collected text as `str`.
- If queue yields first: return the `PermissionPrompt`.
- On re-entry with same session: `run()` sees `_prompt_task` still active → skips creating a new one, races again.
- No `_resume_session` stashing — the caller holds the session and passes it again.

**Public resolution API:**

```python
def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
    future = self._pending_permissions.pop(tool_call_id, None)
    if future is not None and not future.done():
        future.set_result(allowed)
```

### Agent Layer

`Agent` base class gains a generic resolution method:

```python
class Agent(NamedMagicModel, abstract=True):
    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        pass
```

`AcpAgent` overrides to delegate:

```python
class AcpAgent(Agent):
    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        self.transport.resolve_permission(tool_call_id, allowed)
```

`AcpAgent.call()` returns normally when a permission prompt arrives:

```python
run_result = await self.transport.run(run_input, session)
if isinstance(run_result, PermissionPrompt):
    return AssistantMessage(content=[run_result]), []
```

**Deleted:** `PermissionRequestSignal`, `create_session()` override, `_resume_session` access.

### PermissionAction

Pure data, no callbacks:

```python
class PermissionAction(Action):
    task: PendingTaskStep
    permission: Permission
    tool_call_id: str
    role: str
```

`role` is set by `AgentState` so the caller knows which accumulated_permissions key to update without needing access to the state object.

No `_resolve`. No `__eq__`/`__hash__` overrides. No `options` dict. Fully serializable.

`status_from_action` returns `"pending_permission"` (already in place).

### Accumulated Permissions

Permission decisions persist across re-entries via `PendingTaskStep`:

```python
class PendingTaskStep(TaskStep):
    accumulated_permissions: dict[str, Permissions] = Field(default_factory=dict)
```

Keyed by **role**, not state name. A role is a logical identity that can be shared across states — states sharing a role share accumulated permissions (and eventually session history).

`AgentState` gains a `role` field:

```python
class AgentState(State):
    role: str | None = None  # defaults to state_name if not set
```

**Merge on entry:**

```python
role = self.role or state_name
base = self.permissions.permissions
accumulated = task.accumulated_permissions.get(role, Permissions()).permissions
session.permissions = Permissions(permissions=base + accumulated)
```

Base permissions (from state config) come first; accumulated permissions (from user decisions) come after, so user decisions take precedence in the last-match-wins policy.

**After resolution:** The caller appends the resolved permission to `action.task.accumulated_permissions[role]` before resubmitting. The next entry into any state with the same role includes the decision, so the same tool kind does not re-prompt.

### Session Continuity

The ACP session_id must survive across re-entries after a permission prompt. `AgentState` stashes `session.session_id` in the task context under `_acp_session_id` before returning a `PermissionAction`, and reads it back on re-entry to reconstruct the session. The key is stripped after reading to prevent downstream states from inheriting stale transport state.

```python
# On re-entry
session_id = task.get_context().pop("_acp_session_id", None)
session = Session(session_id=session_id) if session_id else self.agent.create_session()

# Before returning PermissionAction
task_context = {"_acp_session_id": session.session_id}
# ... return PermissionAction with context stashed on task ...
```

### Caller Usage Pattern

```python
runner = Runner()
async with runner.start(workflow):
    step = workflow.process_initial_step(InitialTaskStep.create(workflow.name, message))
    while True:
        action = await workflow.process_step(step)
        if isinstance(action, PermissionAction):
            action.permission.allowed = True  # or False, or inspect and decide
            agent.resolve_permission(action.tool_call_id, action.permission.allowed)
            # Persist the decision
            perms = action.task.accumulated_permissions.setdefault(action.role, Permissions())
            perms.add_permission(action.permission)
            # Resubmit
            step = action.task
        elif isinstance(action, StopAction):
            break
```

## What Changes

| Item | Before | After |
|------|--------|-------|
| `PermissionPrompt` location | `transport.py` (dataclass) | `messages.py` (`Content` subclass) |
| `PermissionPrompt` fields | `permission_id`, `title`, `kind`, `options: list[PermissionOption]`, `tool_call: ToolCallUpdate`, `_resolve` | `tool_call_id`, `title`, `permission: Permission` |
| `PermissionAction` fields | `permission_id`, `prompt`, `options: list[dict]`, `_resolve` | `permission: Permission`, `tool_call_id`, `role` |
| Signal mechanism | `PermissionRequestSignal` exception | Normal return via `AssistantMessage` content |
| Transport state | Single attrs (`_pending_permission`, `_resume_session`, `_permission_event`) | Dict (`_pending_permissions`) + Queue (`_permission_queue`) |
| Resolution | `_resolve` callback threaded through layers | `Agent.resolve_permission(tool_call_id, allowed)` public API |
| Permission persistence | None (ephemeral) | `PendingTaskStep.accumulated_permissions` keyed by role |
| Session resume | `_resume_session` on transport, `create_session()` override | Session_id in task context, stripped after read |

## What's Deleted

- `PermissionRequestSignal` class
- `_resolve` callbacks on `PermissionPrompt` and `PermissionAction`
- `_resume_session` on transport
- `_pending_permission` / `_pending_permission_request` / `_permission_event` single attrs
- `__eq__` / `__hash__` overrides on `PermissionAction`
- `create_session()` override on `AcpAgent`
- `_make_option_resolver()` on transport
- `PermissionPrompt` dataclass in `transport.py`

# Pluggable Workflow Abstraction + MethodState

**Date:** 2026-03-13
**Status:** Approved

## Overview

Introduce a pluggable `Workflow` abstraction so the `Runner` delegates all routing decisions to the workflow type. Extract `Agent` from the runner as a standalone class. Add `MethodState` as an FSM-specific state type. Rename the existing concrete `Workflow` dataclass to `StateMachineWorkflow`. Design the workflow interface to be forward-compatible with parallel sub-workflow execution.

## Existing types

Unchanged: `Tool`, `Provider`, `FileAccess`, `TaskContext`, `StateTask` (internal), `TaskResult`, `MagicModel`, `TaskStore`.

Changed:
- **`AgentConfig`**: remove `max_turns` and `file_access` (both move to `AgentState`)
- **`PendingTask`**: replace `transitions: list[str]` with `next_state: str` (single fixed transition, matching `UserState.next_state`)
- **`Workflow`** → renamed to **`StateMachineWorkflow`** (see Migration section)

## Migration: `Workflow` rename

The existing `Workflow` dataclass is **renamed to `StateMachineWorkflow`** and becomes a concrete subclass of the new abstract `Workflow` base. All call sites that construct `Workflow(...)` are updated to `StateMachineWorkflow(...)`.

## New types

### `StateResult`

Per-state completion record. Distinct from `TaskResult` (which is the final whole-task output).

```python
@dataclass
class StateResult:
    state_name: str
    output: str                          # text emitted by the state
    payload: dict[str, Any] = field(default_factory=dict)
    error: Exception | None = None
```

`AgentState` sets `payload = {"to_state": ..., "transition_message": ...}`.
`MethodState` sets `payload = {}` on success; `to_state` is read from the state registry, not carried here.

### `SubWorkflow`

```python
@dataclass
class SubWorkflow:
    node_id: str
    workflow: Workflow
    message: str
    context: dict[str, Any] = field(default_factory=dict)
    # context seeds the sub-task's StateTask.context
```

### `NextAction`

```python
@dataclass
class NextAction:
    state: str | None                        # None = terminal
    message: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)
    # merged into StateTask.context; does not affect ContextVar
    park: bool = False
    # True = pause for human input; runner emits pending_input result
    spawn: list[SubWorkflow] = field(default_factory=list)
    # always empty in this iteration; present for interface stability
```

## Architecture

### Responsibilities

| Component | Owns |
|---|---|
| `Agent` | Message history, one LLM completion + tool resolution pass. No turn limit. |
| `AgentState` | Turn loop, turn limit, transition tool, file_access |
| `MethodState` | Arbitrary Python execution, configurable error routing, file_access |
| `UserState` | Pause point; single fixed outgoing transition |
| `Workflow` (abstract) | `setup()` hook, `next()` routing, `get_state()` lookup |
| `StateMachineWorkflow` | FSM state registry, state type dispatch, transition resolution |
| `Worker` | Sets `ContextVar` (with token-based reset) before each `state.execute()` |
| `Runner` | Scheduling, `workflow.setup()`, `workflow.next()`, resume handling |

### `Agent` (generic)

Owns:
- Message history for a single execution thread
- One pass: `Provider.complete()` + tool call processing
- No turn limit — `AgentState` drives the loop

### `AgentState` (FSM-specific)

Fields:
- `agent_config: AgentConfig` (provider, system prompt, tools)
- `turn_limit: int = 20`
- `file_access: FileAccess = FileAccess.NONE`

`execute(state_name: str, task: StateTask) -> StateResult`:
- Loops over `Agent` until transition tool fires or `turn_limit` reached
- Transition tool is injected alongside user tools
- On success: `StateResult(state_name=state_name, output=transition_msg, payload={"to_state":..., "transition_message":...})`
- On turn limit: raises (task failure; no `error_state` escape — deferred)

### `MethodState` (FSM-specific)

Fields:
- `fn: Callable[[], str]` — no arguments; uses `get_task_context()` / `get_scratch_dir()`
- `to_state: str`
- `error_state: str | None = None`
- `file_access: FileAccess = FileAccess.NONE`

`execute(state_name: str, task: StateTask) -> StateResult`:
- Worker has already set the `ContextVar`; `execute()` calls `fn()` directly
- The `task` argument provides `state_name` and `task_id` for the `StateResult`; `StateTask` is an internal type used only at this boundary
- On success: `StateResult(state_name=state_name, output=fn_return, payload={})`
- On exception: if `error_state` set, `StateResult(..., error=exc)`; else re-raise

### `UserState` (FSM-specific)

Fields:
- `next_state: str` — the single fixed outgoing transition (set in config)
- `prompt: str = ""` — question/prompt shown to the user
- `file_access: FileAccess = FileAccess.NONE`

`execute(state_name: str, task: StateTask) -> StateResult`:
- Returns immediately with `StateResult(state_name=state_name, output=self.prompt)`
- `StateMachineWorkflow.next()` returns `NextAction(state=self.next_state, message=self.prompt, park=True)` for this result
- Runner sees `park=True`, stores a `PendingTask(next_state=next_state, ...)`, emits `pending_input` status

**Resume:** `Runner.resume(pending: PendingTask, message: str)` (signature unchanged) constructs a new `StateTask` at `pending.next_state` with the user's message and re-enqueues it directly, bypassing `workflow.next()`.

### `Workflow` (abstract base)

```python
class Workflow(MagicModel, abstract=True):
    name: str
    description: str = ""

    def setup(self, task_id: str, scratch_base: Path) -> Path:
        """Create and return the scratch directory. Called by Runner.submit()."""
        scratch_dir = scratch_base / task_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @abstractmethod
    def next(self, results: dict[str, StateResult]) -> NextAction:
        """Route to the next state given completed results.

        The key `"__root__"` is reserved for the bootstrap call (before any
        state has executed). All Workflow implementations must handle it.
        No real state may be named `"__root__"` — validated at construction.
        """
        ...

    @abstractmethod
    def get_state(self, name: str) -> AgentState | MethodState | UserState: ...
```

`Runner.submit()` calls `workflow.setup()` and removes its direct `mkdir` call.

### `StateMachineWorkflow`

Renamed from the current `Workflow` dataclass. New concrete fields and methods:

`get_state(name: str)` — looks up and returns the state object from the registry. Raises `ValueError` for unknown names.

`next(results)` routing:

- **Bootstrap (`"__root__"` key)**: `NextAction(state=self.initial_state, message=result.output)`
- **`AgentState` result**: reads `payload["to_state"]`; verifies via `get_state(to_state)` that it exists; if target is terminal, returns `NextAction(state=None, message=...)`; otherwise `NextAction(state=to_state, message=payload["transition_message"])`
- **`MethodState` success**: calls `get_state(result.state_name)` to get the `MethodState` config and reads `to_state`; applies same terminal check as above
- **`MethodState` error** (`result.error is not None`): reads `error_state` from config via `get_state(result.state_name)`. `error_state` is always set here (because `execute()` only returns a `StateResult` when `error_state` is set; when `error_state` is `None`, `execute()` re-raises directly and `next()` is never called). Returns `NextAction(state=error_state, message=repr(result.error))`.
- **`UserState` result**: calls `get_state(result.state_name)` to read `next_state`; returns `NextAction(state=next_state, message=result.output, park=True)`

**Terminal detection:** a state is terminal if `StateMachineWorkflow.states[name].terminal` is `True` (preserving the current `State.terminal` field). `StateMachineWorkflow.next()` never returns a state name for a terminal state — it returns `NextAction(state=None)` instead. The runner checks `action.state is None` to detect task completion.

State type dispatch:

```python
{"type": "agent"}   -> AgentState
{"type": "method"}  -> MethodState
{"type": "user"}    -> UserState
```

### `Worker` (ContextVar ownership)

`Worker` is the sole setter of the `ContextVar`. Before calling `state.execute()`:

```python
token = _current.set(TaskContext(task_id=..., scratch_dir=..., file_access=state.file_access))
try:
    result = await state.execute(state_name, task)
finally:
    _current.reset(token)
```

Token-based reset ensures no context leaks between sequential state executions on the same coroutine. State objects never call `_set_context` themselves.

### `Runner` — changed behaviors

External API (`run()`, `submit()`, `resume()`, async context manager) is unchanged.

Internal changes:
- `submit()` delegates scratch dir creation to `workflow.setup()`
- `Worker._process()` calls `workflow.next()` for initial dispatch and subsequent transitions
- `Worker._process()` calls `workflow.get_state(name)` to obtain the state object, then `state.execute(state_name, task)`
- `Worker._process()` no longer contains agent execution logic
- `StepEvent` continues to be emitted after each state execution; exact new fields (`state_type`, etc.) left to implementation

## Parallelism design note

`next(results: dict[str, StateResult])` + `NextAction.spawn` encodes a one-to-many / many-to-one execution graph without coupling to a specific workflow style:

- **Pre-state**: returns `NextAction(spawn=[SubWorkflow(...), ...])` to fan out
- **Post-state**: receives `results` keyed by `node_id`, processes them, optionally loops back

Actual parallel scheduling is deferred to a future spec.

## Data flow

```
Runner.run(workflow, message)
  → workflow.setup(task_id, scratch_base) → scratch_dir
  → enqueue initial StateTask
  → Worker dequeues StateTask
      → bootstrap = StateResult(state_name="__root__", output=message)
      → workflow.next({"__root__": bootstrap}) → NextAction(state="work", ...)
      → state = workflow.get_state("work")
      → Worker sets ContextVar(task_id, scratch_dir, file_access=state.file_access)
      → state.execute("work", task) → StateResult(state_name="work", payload={"to_state":"done",...})
      → Worker resets ContextVar token
      → workflow.next({"work": state_result}) → NextAction(state=None, ...)  # "done" is terminal
      → return TaskResult
```

## Error handling

| Scenario | Outcome |
|---|---|
| `MethodState` exception + `error_state` set | Route to `error_state`, `repr(error)` as message |
| `MethodState` exception + no `error_state` | Task failure |
| `AgentState` turn limit exceeded | Task failure (no `error_state` escape, deferred) |
| Unknown `to_state` at runtime | `ValueError` from `StateMachineWorkflow.next()` |
| Unknown state type in config | `MagicModel` dispatch raises at validation time |

## What is not in scope

- Parallel sub-workflow scheduling (deferred)
- `MethodState` back-connection to calling state (deferred)
- `AgentState` `error_state` escape (deferred; intentional asymmetry with `MethodState`)
- `StepEvent` new fields — exact design left to implementation
- Template values in config for dynamic transitions (deferred)
- Git worktree integration (separate spec)
- Streaming (separate spec)
- Persistence beyond in-memory queue (separate spec)

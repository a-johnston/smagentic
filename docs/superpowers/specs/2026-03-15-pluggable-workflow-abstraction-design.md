# Pluggable Workflow Abstraction + MethodState

**Date:** 2026-03-15
**Status:** Approved

## Overview

Introduce a pluggable `Workflow` abstraction so the `Runner` delegates all routing and execution to the workflow type. Extract `Agent` from the runner as a standalone class. Add `MethodState` and `TerminalState` as FSM-specific state types. Rename the existing concrete `Workflow` dataclass to `StateMachineWorkflow`. Design the workflow interface to be forward-compatible with parallel sub-workflow execution.

The runner's interface with workflows uses only the shared action/result types (`NextAction`, `PendingAction`, `StateResult`). The runner never references concrete workflow-internal state types (`AgentState`, `MethodState`, `UserState`, `TerminalState`).

## Existing types

Unchanged: `Tool`, `Provider`, `FileAccess`, `TaskContext`, `StateTask` (internal), `TaskResult`, `MagicModel`, `TaskStore`.

Changed:
- **`AgentConfig`**: remove `max_turns` and `file_access` (both move to `AgentState`)
- **`PendingTask`**: restore `transitions: list[str]` (was narrowed to `next_state: str` in a prior draft — reverted). Also add `previous_state_name: str` and `previous_state_message: str` for display.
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
`MethodState` sets `payload = {}` on success; `to_state` is read from the state registry internally, not carried here.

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

Describes an immediately runnable next step.

```python
@dataclass
class NextAction:
    state: str | None                        # None = terminal
    message: str = ""
    file_access: FileAccess = FileAccess.NONE
    # Worker uses this to set up TaskContext before calling execute_state()
    context_updates: dict[str, Any] = field(default_factory=dict)
    # merged into StateTask.context; does not affect ContextVar
    spawn: list[SubWorkflow] = field(default_factory=list)
    # always empty in this iteration; present for interface stability
```

### `PendingAction`

Describes a pause point requiring human input. Returned by `Workflow.next()` when execution should halt until the user responds.

```python
@dataclass
class PendingAction:
    transitions: list[str]           # possible states the user may direct execution to
    prompt: str                      # configured prompt text for this pause point
    previous_state_name: str = ""
    previous_state_message: str = ""
```

The runner stores a `PendingTask` from a `PendingAction` (copying `transitions`, `prompt`, `previous_state_name`, `previous_state_message`) and emits a `pending_input` `TaskResult`. `Runner.resume(pending: PendingTask, message: str, to_state: str)` re-enqueues execution at `to_state` directly, bypassing `workflow.next()`.

## Architecture

### Responsibilities

| Component | Owns |
|---|---|
| `Agent` | Message history, one LLM completion + tool resolution pass. No turn limit. |
| `AgentState` | Turn loop, turn limit, transition tool injection, file_access |
| `MethodState` | Arbitrary Python execution, configurable error routing, file_access |
| `UserState` | Config node only — declares pause prompt and allowed transitions. Never executed. |
| `TerminalState` | Config node only — marks workflow completion. Never executed. |
| `Workflow` (abstract) | `setup()`, `initial_action()`, `next()`, `execute_state()` |
| `StateMachineWorkflow` | FSM state registry, state type dispatch, internal routing |
| `Worker` | Sets `ContextVar` (token-based) before `execute_state()`, drives the action loop |
| `Runner` | Scheduling, `workflow.setup()`, resume handling |

### `Agent` (generic)

Owns:
- Message history for a single execution thread
- One pass: `Provider.complete()` + tool call processing
- No turn limit — `AgentState` drives the loop

### `AgentState` (FSM-specific, internal to `StateMachineWorkflow`)

Fields:
- `agent_config: AgentConfig` (provider, system prompt, tools)
- `turn_limit: int = 20`
- `file_access: FileAccess = FileAccess.NONE`

`execute(state_name: str, task: StateTask) -> StateResult`:
- Loops over `Agent` until transition tool fires or `turn_limit` reached
- Transition tool is injected alongside user-configured tools
- On success: `StateResult(state_name=state_name, output=transition_msg, payload={"to_state":..., "transition_message":...})`
- On turn limit: raises (task failure; no `error_state` escape — deferred)

### `MethodState` (FSM-specific, internal to `StateMachineWorkflow`)

Fields:
- `fn: Callable[[], str]` — no arguments; accesses task context via `get_task_context()` / `get_scratch_dir()`
- `to_state: str`
- `error_state: str | None = None`
- `file_access: FileAccess = FileAccess.NONE`

`execute(state_name: str, task: StateTask) -> StateResult`:
- Worker has already set the `ContextVar`; `execute()` calls `fn()` directly
- On success: `StateResult(state_name=state_name, output=fn_return, payload={})`
- On exception with `error_state` set: returns `StateResult(..., error=exc)` — `next()` routes to `error_state`
- On exception with no `error_state`: re-raises — `next()` is never called for this case

Note: A richer `fn` signature (e.g. receiving `MethodState` config and/or returning `StateResult` directly) is deferred. The current `Callable[[], str]` can be extended without breaking the broader refactor.

### `UserState` (FSM-specific, config-only)

Fields:
- `transitions: list[str]` — allowed next states the user may select
- `prompt: str = ""` — question/prompt shown to the user
- `file_access` — not applicable (UserState is never executed)

`UserState` has no `execute()` method. When `StateMachineWorkflow.next()` resolves a transition targeting a `UserState`, it returns a `PendingAction` immediately. The runner never calls `workflow.execute_state()` for a `UserState`.

### `TerminalState` (FSM-specific, config-only)

Fields: none in this iteration (a `status: str` or `description: str` field is a natural addition later, analogous to how `UserState` carries a `prompt`).

`TerminalState` has no `execute()` method. When `StateMachineWorkflow.next()` resolves a transition targeting a `TerminalState`, it returns `NextAction(state=None)`. The runner never calls `workflow.execute_state()` for a `TerminalState`.

Replaces `terminal: bool` on the current `State` dataclass. Enables multiple distinct terminal states (e.g. one for clean completion, one for error completion).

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
    def initial_action(self, message: str, context: dict[str, Any]) -> NextAction:
        """Return the action for the first state, given the initial message."""
        ...

    @abstractmethod
    def next(self, results: dict[str, StateResult]) -> NextAction | PendingAction:
        """Given completed state results, return the next action or a pending pause.

        In sequential execution `results` always contains exactly one entry: the
        state that just finished. In the future fan-out case, `results` will contain
        one entry per spawned sub-workflow (keyed by SubWorkflow.node_id). Workflows
        must not assume the dict contains more than one entry in this iteration.
        """
        ...

    @abstractmethod
    def execute_state(self, state_name: str, task: StateTask) -> StateResult:
        """Execute the named state and return its result."""
        ...
```

The runner interacts with workflows only through these methods and the shared types (`NextAction`, `PendingAction`, `StateResult`). No concrete state types cross this boundary.

`Runner.submit()` calls `workflow.setup()` instead of creating the scratch dir itself.

### `StateMachineWorkflow`

Renamed from the current `Workflow` dataclass. Implements all three abstract methods:

**`initial_action(message, context) -> NextAction`:**
Returns `NextAction(state=self.initial_state, message=message, file_access=<initial state's file_access>)`.

**`execute_state(state_name, task) -> StateResult`:**
Looks up the state from the internal registry by name. Dispatches to `AgentState.execute()` or `MethodState.execute()`. (`UserState` and `TerminalState` are never passed to `execute_state()` — `next()` handles them before returning to the runner.)

**`next(results) -> NextAction | PendingAction`:**

State type dispatch (by looking up `result.state_name` in the registry):

- **`AgentState` result**: reads `payload["to_state"]`; looks up target internally. If `TerminalState` → `NextAction(state=None, message=...)`. If `UserState` → `PendingAction(transitions=..., prompt=..., previous_state_name=result.state_name, previous_state_message=result.output)`. Otherwise → `NextAction(state=to_state, message=payload["transition_message"], file_access=<target state's file_access>)`.
- **`MethodState` success**: looks up `to_state` from state config. Same terminal/user/normal dispatch as above. (`to_state` may legally name a `UserState` or `TerminalState`; when it names a `UserState`, `previous_state_name = result.state_name` and `previous_state_message = result.output`, same as the `AgentState` case.)
- **`MethodState` error** (`result.error is not None`): `error_state` is always set here (when `error_state` is `None`, `execute()` re-raises directly and `next()` is never called for that case). Returns `NextAction(state=error_state, message=repr(result.error), file_access=<error_state's file_access>)`.

State type dispatch uses `MagicModel`:

```python
{"type": "agent"}    -> AgentState
{"type": "method"}   -> MethodState
{"type": "user"}     -> UserState
{"type": "terminal"} -> TerminalState
```

Validation at construction: no state may be named `"__root__"` (reserved) and all transition targets must exist in the registry.

### `Worker` (ContextVar ownership)

`Worker` is the sole setter of the `ContextVar`. It reads `file_access` from `NextAction.file_access` (not from the state object directly):

```python
action = workflow.initial_action(message, context)
while True:
    if isinstance(action, PendingAction):
        # store PendingTask, emit pending_input result, stop
        break
    if action.state is None:
        # terminal
        break
    # Apply context_updates and advance the step counter before execution
    task = task.next_step(action.state, action.message, action.context_updates)
    token = _current.set(TaskContext(task_id=..., scratch_dir=..., file_access=action.file_access))
    try:
        result = await workflow.execute_state(action.state, task)
    finally:
        _current.reset(token)
    action = workflow.next({action.state: result})
```

`StateTask.next_step()` increments `step`, merges `context_updates`, and sets `state_name` and `message` on the new task object. `TaskResult.steps` is derived from the final `StateTask.step`. The initial `StateTask` (created at `submit()` time) has `step=0`; each iteration increments it, so `steps` equals the number of states executed.

Token-based reset ensures no context leaks between sequential state executions on the same coroutine.

### `Runner` — changed behaviors

External API (`run()`, `submit()`, `resume()`, async context manager) is unchanged.

`Runner.resume(pending: PendingTask, message: str, to_state: str)` — unchanged signature. Constructs a new `StateTask` at `to_state` and re-enqueues directly, bypassing `workflow.next()`. The new `StateTask` continues the step counter from `PendingTask.step` (the step at which the task was parked), so `TaskResult.steps` reflects the total number of states executed across the full task lifetime including pre-pause states.

Internal changes:
- `submit()` delegates scratch dir creation to `workflow.setup()`
- `Worker._process()` uses the action loop above instead of direct state dispatch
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
      → action = workflow.initial_action(message, context)
        → NextAction(state="work", file_access=NONE, ...)
      → Worker sets ContextVar(task_id, scratch_dir, file_access=NONE)
      → result = workflow.execute_state("work", task)
        → AgentState.execute(...) → StateResult(state_name="work", payload={"to_state":"done",...})
      → Worker resets ContextVar token
      → action = workflow.next({"work": result})
        → target "done" is TerminalState → NextAction(state=None, ...)
      → terminal → return TaskResult
```

## Error handling

| Scenario | Outcome |
|---|---|
| `MethodState` exception + `error_state` set | `execute()` returns `StateResult(error=exc)`; `next()` routes to `error_state` |
| `MethodState` exception + no `error_state` | `execute()` re-raises; task failure |
| `AgentState` turn limit exceeded | `execute()` raises; task failure (no `error_state` escape, deferred) |
| Unknown `to_state` at runtime | `ValueError` from `StateMachineWorkflow.next()` |
| Unknown state type in config | `MagicModel` dispatch raises at validation time |

## What is not in scope

- Parallel sub-workflow scheduling (deferred)
- `MethodState` back-connection to calling state (deferred)
- `AgentState` `error_state` escape (deferred; intentional asymmetry with `MethodState`)
- `TerminalState.status` / description field (deferred; natural extension later)
- Transitions map `{state: description}` instead of `list[str]` (deferred)
- `MethodState.fn` richer signature e.g. receiving `MethodState` config or returning `StateResult` (deferred)
- Base `Action` supertype for `NextAction` / `PendingAction` union (deferred; trivial refactor)
- `StepEvent` new fields — exact design left to implementation
- Template values in config for dynamic transitions (deferred)
- Git worktree integration (separate spec)
- Streaming (separate spec)
- Persistence beyond in-memory queue (separate spec)

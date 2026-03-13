# Pluggable Workflow Abstraction + MethodState

**Date:** 2026-03-13
**Status:** Approved

## Overview

Introduce a pluggable `Workflow` abstraction so the `Runner` delegates all routing decisions to the workflow type. Refactor `Agent` out of the runner as a standalone class. Add `MethodState` as an FSM-specific state type. Design the workflow interface to be forward-compatible with parallel sub-workflow execution.

## Architecture

### Responsibilities

| Component | Owns |
|---|---|
| `Agent` | Message history, one completion + tool resolution pass |
| `AgentState` | Turn limit, transition tool, detecting "job done" |
| `MethodState` | Arbitrary Python execution, configurable error routing |
| `Workflow` (abstract) | `setup()` hook, `next(results) -> NextAction` routing |
| `StateMachineWorkflow` | FSM transition logic, state type dispatch |
| `Runner` | Dependency-aware scheduling ("what to run", not "how") |

### `Agent` (generic)

Extracted from the current runner/worker. Owns:
- Message history for a single task execution
- One round of LLM completion + tool call resolution
- No turn limit — callers drive the loop

The agent is not FSM-aware. It accepts a system prompt, a set of tools, and a message; it returns a completion result.

### `AgentState` (FSM-specific)

Wraps `Agent`. Owns:
- Turn limit (better placed here than in the runner — `AgentState` knows whether the agent called the transition tool vs. made ordinary tool calls)
- The transition tool definition
- Detecting completion (transition tool invoked) vs. continuation (more tool calls needed)

Returns a typed result that `StateMachineWorkflow.next()` can route from.

### `MethodState` (FSM-specific)

Runs an arbitrary Python callable within the task context. Fields:
- `fn: Callable[[StateTask], str]` — receives the current task, returns the outgoing message
- `to_state: str` — transition target on success
- `error_state: str | None = None` — transition target on exception; if `None`, the exception propagates

`MethodState` has access to the task `ContextVar` (scratch dir, file access) like any other state.

### `Workflow` (abstract base)

```python
class Workflow(MagicModel, abstract=True):
    name: str
    description: str = ""

    def setup(self, task_id: str, scratch_base: Path) -> Path:
        """Create and return the scratch directory for this task."""
        scratch_dir = scratch_base / task_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @abstractmethod
    def next(self, results: dict[str, TaskResult]) -> NextAction:
        """Given completed results, return the next action."""
        ...
```

`MagicModel` provides `{"type": "state_machine"}` → `StateMachineWorkflow` dispatch for config loading.

The base class `setup()` handles scratch directory creation. Subclasses may override to add additional setup (e.g. git worktree init).

### `NextAction`

```python
@dataclass
class SubWorkflow:
    node_id: str               # unique identifier within parent task
    workflow: Workflow
    message: str
    context: dict[str, Any] = field(default_factory=dict)

@dataclass
class NextAction:
    state: str | None                        # None = terminal
    message: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)
    spawn: list[SubWorkflow] = field(default_factory=list)
```

`state: None` signals task completion. `spawn` carries sub-workflows to execute before the next state is entered. For now `spawn` is always empty; the field exists to make the interface forward-compatible with parallel fan-out without a breaking change.

### `Workflow.next` signature

```python
def next(self, results: dict[str, TaskResult]) -> NextAction:
```

`results` maps node identifiers to completed `TaskResult` objects. On initial dispatch, the runner passes `{"__root__": initial_task_result}`. After sub-workflows complete, the runner re-calls `next` with `{node_id: result, ...}` for all spawned sub-workflows. The workflow never sees scheduling infrastructure — it only sees a dict of completed results.

This is forward-compatible: adding parallel sub-workflows requires no change to the `Workflow` interface, only to the runner's scheduling logic.

### `StateMachineWorkflow`

Implements `next()` by inspecting the completed result's state type:

- **`AgentState` result**: reads the transition tool output from the completion, resolves `to_state`, returns `NextAction(state=to_state, message=...)`
- **`MethodState` result (success)**: returns `NextAction(state=to_state, message=...)`
- **`MethodState` result (error)**: returns `NextAction(state=error_state, message=error_repr)` if `error_state` is set; otherwise propagates the exception
- **`UserState`**: runner parks the task until external input is provided (no change from current behavior)

States use `MagicModel` type dispatch:

```python
{"type": "agent"}   -> AgentState
{"type": "method"}  -> MethodState
{"type": "user"}    -> UserState
```

### `Runner` (revised role)

The runner becomes a dependency-aware scheduler:

1. Receives a `NextAction` from `workflow.next()`
2. If `spawn` is empty: execute the indicated state immediately
3. If `spawn` is non-empty: enqueue each sub-workflow, park the parent task, re-call `workflow.next()` with all sub-results once they complete

For this iteration, `spawn` is always empty. The runner's internal structure changes (it no longer owns agent execution logic directly), but its external API (`Runner.run()`, `Runner.submit()`) is unchanged.

## Parallelism design note

The `next(results: dict[str, TaskResult])` + `spawn: list[SubWorkflow]` shape intentionally encodes a one-to-many / many-to-one execution graph. A workflow config expresses this as two states:

- **Pre-state**: sets up and spawns sub-workflows (returns `NextAction` with `spawn` populated)
- **Post-state**: receives all sub-results, processes them, optionally loops back to pre-state

This avoids coupling the interface to any particular workflow style. The "awkward" tree→FSM reduction for fan-out/fan-in is handled by smagentic infrastructure, not user config.

Actual parallel scheduling (topological ordering, concurrent execution) is deferred to a future spec.

## Data flow

```
Runner.run(workflow, message)
  → workflow.setup(task_id, scratch_base) → scratch_dir
  → Runner enqueues initial StateTask
  → Worker dequeues StateTask
      → workflow.next({"__root__": initial}) → NextAction
      → if NextAction.spawn: enqueue sub-workflows, park
      → else: execute state (AgentState / MethodState / UserState)
          → set ContextVar (task_id, scratch_dir, file_access)
          → run Agent loop (AgentState) or callable (MethodState)
          → produce TaskResult
      → workflow.next({node_id: result}) → NextAction
      → repeat until NextAction.state is None
  → return TaskResult
```

## Error handling

- `MethodState` exceptions route to `error_state` if configured, otherwise propagate to the runner as task failure
- `AgentState` turn limit exceeded: treated as a task error (no silent swallowing)
- Unknown `to_state` in transition: `ValueError` at workflow validation time (existing behavior)

## What is not in scope

- Parallel sub-workflow scheduling (deferred)
- `MethodState` back-connection to calling state (deferred)
- Template values in config for dynamic transitions (deferred)
- Git worktree integration (separate spec)
- Streaming (separate spec)
- Persistence beyond in-memory queue (separate spec)

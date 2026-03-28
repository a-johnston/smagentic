# smagentic Server & Web API — Design Spec

**Date:** 2026-03-28

## Overview

Add a lightweight HTTP server to smagentic that hosts the task runner and exposes a minimal REST API. Intended to run as a daemon or home-server service behind a reverse proxy that handles auth and routing. All security, TLS, and access control are out of scope.

---

## Module Structure

New subpackage `smagentic/server/`:

```
smagentic/server/
├── __init__.py       # exports create_app
├── __main__.py       # CLI entry point
├── app.py            # FastAPI app factory + lifespan
└── routes.py         # endpoint handlers
```

New dependencies: `fastapi`, `uvicorn[standard]`.

---

## Entry Point

```
python -m smagentic.server config1.yaml config2.yaml [--host 0.0.0.0] [--port 8000]
```

- Accepts one or more config file paths as positional arguments; at least one is required.
- Each file is loaded independently as its own `Config` instance via `Config.load(path)`. Configs are never merged.
- Workflow names are namespaced as `<config-stem>/<workflow-name>` (e.g. `code_review/summarize`). The `workflow.name` field is rewritten to the namespaced form immediately after loading so that `step.workflow_name` validation inside the runner remains consistent.
- If two configs produce the same namespaced name it is a startup error.
- The server creates one `Runner` (default `num_workers=1`) and one `TaskStore` (default path) shared across all loaded configs. `Config` no longer carries runner or store fields.
- The `Runner` and `TaskStore` are started in the FastAPI lifespan and stopped on shutdown.

---

## Interface Change: `Workflow.process_initial_step`

`Workflow.get_initial_step(message, context)` is renamed to:

```python
def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep
```

`InitialTaskStep` (already in `task.py`) is a `FinalizedTaskStep` subclass with `state_name: Literal[""]`. It is the designated input type for new tasks and can gain fields (initial context, priority, etc.) without further signature changes.

`StateMachineWorkflow.process_initial_step` returns `step.next_task(self.initial_state)`.

`Runner.run()` (the convenience method for direct Python use) is updated to construct an `InitialTaskStep` internally.

---

## `TaskResult` Change

`TaskResult.final_step: FinalizedTaskStep` is replaced by `TaskResult.last_action: Action`. This allows any terminal action — including `PendingAction` — to be conveyed through the results queue without lossy conversion.

`into_result()` moves from `FinalizedTaskStep` to the `Action` subclasses:

- `StopAction.into_result()` — status `SUCCESS` or `ERROR` based on `task.exception`
- `PendingAction.into_result()` — status `PENDING_INPUT`

`FinalizedTaskStep.into_result()` is removed. Call sites in the worker and `Runner.run()` are updated accordingly.

The `GET /tasks/{task_id}` response field previously named `result.final_step` becomes `result.last_action` (the serialized `Action`). Consumers that need the finalized step extract it from `last_action` when status is `success` or `error`.

---

## `PendingAction` Handling

When the worker receives a `PendingAction` from `workflow.process_step`, it:
1. Saves the full `PendingAction` to the `TaskStore`.
2. Calls `action.into_result()` and puts the `TaskResult` (status `PENDING_INPUT`) into the `_results` queue.

This keeps the result collection path uniform — the registry only needs to read from one queue.

---

## In-Memory Task Registry

The server maintains a `TaskRegistry` (an in-memory dict keyed by `task_id`). Status values:

| Status | Meaning |
|---|---|
| `running` | Step accepted and enqueued or actively processing |
| `pending_input` | Task paused; full `PendingAction` in `last_action` of the stored `TaskResult` |
| `success` | Task completed successfully; `TaskResult` available |
| `error` | Task completed with an error; `TaskResult` available |

**Result collection:** The registry runs a background asyncio loop reading from the runner's `_results` queue. All terminal outcomes (`StopAction`, `PendingAction`) arrive as `TaskResult` objects through the same queue.

Entries are created in the registry at `POST /tasks` time with status `running` and updated as outcomes arrive.

No persistence — the registry is lost on restart. `TaskStore` retains pending tasks on disk across restarts, but registry rebuild is out of scope.

---

## API Endpoints

### `POST /tasks`

Enqueue a new or resumed task step.

**Request body:** any serialized `TaskStep` (MagicModel discriminates by `type` field).

**Typical payloads:**
- `InitialTaskStep` — new task. The API layer calls `workflow.process_initial_step(step)` synchronously to obtain a `PendingTaskStep`, then enqueues it via `runner.submit`. Errors from `process_initial_step` (unknown state, validation failure) are returned immediately as `4xx` rather than surfacing later from the worker.
- `PendingTaskStep` — resume a paused task or submit an arbitrary next step directly.

**Resume flow (client side):** The client retrieves the `PendingAction` from `GET /tasks/{task_id}`, uses `PendingTaskStep.finalize(message, ...) → FinalizedTaskStep` and `FinalizedTaskStep.next_task(chosen_state) → PendingTaskStep` to construct the next step, then POSTs it. The client must use the smagentic library; this is expected.

**Responses:**
- `201 Created` — body: `{"task_id": "<uuid>"}`. The `task_id` is echoed from the submitted step, not generated by the server.
- `404 Not Found` — `workflow_name` not known to this server.
- `409 Conflict` — a new task (`InitialTaskStep`) was submitted with a `task_id` already in the registry.
- `422 Unprocessable Entity` — malformed body (FastAPI default).
- `500 Internal Server Error` — unexpected error, detail string included.

Re-submissions with an existing `task_id` are only a conflict for `InitialTaskStep`. `PendingTaskStep` submissions for an existing task are allowed (resume / error recovery).

---

### `GET /tasks`

List all tasks known to the registry.

**Response `200 OK`:** JSON array of task summary objects:
```json
[
  {
    "task_id": "...",
    "workflow_name": "code_review/summarize",
    "status": "running",
    "step": 3
  }
]
```

`step` is the step counter of the most recently submitted or completed `TaskStep` for that task. For in-flight tasks this may lag behind the worker's current position.

---

### `GET /tasks/{task_id}`

Get full task detail.

**Response `200 OK`:**
```json
{
  "task_id": "...",
  "workflow_name": "...",
  "status": "...",
  "step": 3,
  "result": { ... },         // present (non-null) only when status is "success" or "error"
  "pending_action": { ... }  // present (non-null) only when status is "pending_input"
}
```

- `result` is the serialized `TaskResult` (includes `last_action: Action`). For `success`/`error`, `last_action` is a `StopAction` containing the final `FinalizedTaskStep`.
- `pending_action` is the `PendingAction` extracted from `result.last_action` (includes `task: PendingTaskStep`, `prompt`, `transitions`). The `transitions` list tells the client which states are valid for `next_task()` when constructing the resume step.
- For `running` status, `result` and `pending_action` are absent from the response object.

**Response `404 Not Found`** — task ID not known to this server.

---

## Error Handling

- Unknown `workflow_name` → `404`
- `InitialTaskStep` with duplicate `task_id` → `409`
- `process_initial_step` raises → `400` with error detail
- Malformed body → `422`
- All other server errors → `500` with detail string

---

## Out of Scope

- Authentication and authorization (handled by reverse proxy)
- TLS
- Persistence / registry rebuild on restart
- Dynamic workflow registration via API
- Streaming task output
- CLI client (future work)
- Configurable runner workers or store path via CLI (future server config)

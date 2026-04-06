# smagentic — Claude Code guidance

## Project overview

`smagentic` is a library for composing LLM agents through structured workflows.

- **`smagentic/agents/agent.py`** — `Agent` abstract base; `CommonAgent` is the LLM-backed default
- **`smagentic/agents/acp/`** — `AcpAgent` + `StdioAcpTransport`: delegates to an external ACP process over stdio; text-based tool call protocol, per-session permission handling
- **`smagentic/workflows/`** — base `Workflow`, concrete state machine implementation
- **`smagentic/runner.py`** — `Runner` executes workflows via workers; handles sub-workflow spawning and blocked task management
- **`smagentic/tool.py`** — `Tool`; `tool` wraps callables; `return_to_workflow=True` exits the agent loop back to the workflow
- **`smagentic/messages.py`** — message/content types (`UserMessage`, `AssistantMessage`, `ToolMessage`, etc.)
- **`smagentic/toolbox.py`** — `Toolbox` / `CommonToolbox`
- **`smagentic/mcp.py`** — `McpToolbox`: connects to external MCP servers and wraps their tools as smagentic `Tool` instances
- **`smagentic/context.py`** — `TaskContext`, `RunnerContext` (contextvar), `FileAccess` enum
- **`smagentic/cli.py`** — `smagentic` CLI entry point; `host` subcommand launches the server

## Commands

All Python tooling runs through `uv`. Never call `python`, `pytest`, `ruff`, or `ty` directly — they are not on PATH outside the venv.

```bash
uv run pytest              # run tests
uv run pytest tests/foo.py # run a specific test file
uv run ruff check . --fix  # lint
uv run ruff format .       # format
uv run ty check .          # type check
```

Pre-commit hooks (`prek`) run automatically on `git commit`. To run them manually:

```bash
uv run prek run --all-files
```

Hook config is in `.pre-commit-config.yaml` (hooks use `language: system`, so they resolve from the active venv via uv).

## Python version notes

- Requires Python 3.14+
- Annotations are deferred by default (PEP 649) — no `from __future__ import annotations` needed
- `except A, B:` (no `as`) is valid per PEP 758; `except (A, B) as exc:` is still required when binding the exception

## Testing

- `pytest-asyncio` in `auto` mode — no `@pytest.mark.asyncio` needed (though explicit markers are harmless)
- `asyncio_mode = "auto"` is set in `pyproject.toml`
- Async private methods (`_ensure_connected`, `_wait_for_server`) are tested directly via `agent._method()`

## MagicModel / NamedMagicModel

Defined in `smagentic/magic.py`. These are the foundation for all polymorphic models in the project.

**`MagicModel`** is a Pydantic `BaseModel` that dispatches to subclasses based on a discriminator field (default: `"type"`). When you call `Foo.model_validate({"type": "bar", ...})`, it returns a `Bar` instance. The discriminator key is injected automatically and defaults to the snake-cased class name with the base name stripped (e.g. `CommonAgent` → `"common"`).

`__init_subclass__` parameters:
- `abstract=True` — prevents direct instantiation
- `key="name"` — explicit discriminator value instead of auto-derived
- `default="name"` — subclass to use when no discriminator is present in the data
- `meta=True` — marks as an extension base (like `NamedMagicModel` itself); incompatible with other options

`model_dump()` and `model_dump_json()` always use `serialize_as_any=True` so concrete subclass fields are included.

**`NamedMagicModel`** extends `MagicModel` with a `name: str` field and a hierarchical instance registry (`MagicInstanceContext`). When validating a nested structure with `MagicInstanceContext` as the context (the default), named instances are registered in the enclosing frame and can be referenced by string name elsewhere in the same structure. Used for `Agent`, `Tool`, `Toolbox`, `Workflow`, etc.

`meta_from_key(kind_sep=":")` — a `BeforeValidator` for `dict[str, NamedMagicModel]` fields that infers `name` (and optionally `type`) from the dict key, e.g. `"common:my-agent"` → `{"type": "common", "name": "my-agent"}`.

## Tasks and actions

**`TaskStep`** (`smagentic/task.py`) represents a single step in a running workflow task. Two live subtypes:

- **`PendingTaskStep`** — active, in-progress step. Has `finalize(message, exception?, context_updates?) -> FinalizedTaskStep`.
- **`FinalizedTaskStep`** — completed step. Carries `message`, optional `exception` string, and `context: dict`. Has `next_task(next_state_name, spawned_task_ids?) -> PendingTaskStep` to advance.
- **`InitialTaskStep`** — a `FinalizedTaskStep` with `state_name=""`, created via `InitialTaskStep.create(workflow_name, message, context?)` to start a task.

All steps share: `task_id` (stable across steps), `step_id` (unique per step), `step` (counter), `workflow_name`, `state_name`, `context: dict`, `maybe_previous`.

**Context instance helpers** on `TaskStep` base: `context_get_instance[T](model_cls) -> T | None` reads a Pydantic model from the `__models__` context key (keyed by FQN). `PendingTaskStep` adds mutable helpers: `context_put_instance[T](model_cls, instance)` and `context_pop_instance[T](model_cls) -> T | None`.

`PendingTaskStep` also carries:
- `accumulated_permissions: dict[str, Permissions]` — keyed by role, persists permission decisions across re-entries
- `spawned_task_ids: list[str]` — IDs of sub-workflow tasks that must complete before this step executes

**`SpawnResult`** (`smagentic/task.py`) — `workflow_name`, `status`, `last_message` — represents a completed sub-workflow outcome, stored in context under `__spawn_results__` when dependencies resolve.

**`Action`** (`smagentic/actions.py`) is the return value from a workflow state, always carrying a `task` field:

- **`NextAction(task, spawned_steps)`** — continue to the next state; `spawned_steps: list[PendingTaskStep]` carries prepared sub-workflow steps for the Runner to queue
- **`PendingAction(task, prompt, transitions)`** — pause and wait for user input with named transition options
- **`PermissionAction(task, permission, tool_call_id, role)`** — pause for an interactive permission decision; the caller sets `permission.allowed` and resubmits the task
- **`StopAction(task: FinalizedTaskStep)`** — terminal; workflow is done

`AnyAction = NextAction | PendingAction | PermissionAction | StopAction` is the union type alias.

## Runner and sub-workflow spawning

**`Runner`** (`smagentic/runner.py`) orchestrates workflow execution with async workers.

- `Runner.start(*workflows)` registers workflows and spawns workers. `Runner.run(workflow, message)` is the convenience method for single-workflow execution.
- `Runner.store: TaskStore` (defaults to `MemoryTaskStore`) tracks actions for spawn dependency resolution.
- Workers set a `RunnerContext` contextvar before processing each task (see below), providing the workflow registry to states without parameter threading.

**Sub-workflow spawning:** An `AgentState` can spawn child workflows via the `spawn_workflow` tool (injected when `RunnerContext.workflows` is available). The tool validates the workflow name, creates `InitialTaskStep`, calls `process_initial_step()`, and records the task ID on `task.spawned_task_ids`. Spawned `PendingTaskStep` objects accumulate and are returned via `NextAction.spawned_steps` for the Runner to queue.

**Blocked task handling:** When a worker dequeues a task with `spawned_task_ids`, it calls `store.resolve_spawns()`. If all children are `StopAction`, their results are stored in context and execution proceeds. If not, the task moves to a `_blocked` dict. When any `StopAction` is collected, blocked tasks that depended on the completed task are re-queued.

## RunnerContext

**`RunnerContext`** (`smagentic/context.py`) is a dataclass with `workflows: dict[str, Workflow]`, set on a contextvar by the Runner's Worker for the duration of each task step. Read via `get_runner_context() -> RunnerContext | None`. This avoids threading the workflow registry through `Workflow.process_step` and `State.execute` interfaces.

## MCP toolbox

**`McpToolbox`** (`smagentic/mcp.py`) connects to an external MCP server and wraps its tools as smagentic `Tool` instances.

Transport configuration uses `McpTransport` subclasses:
- **`StdioMcpTransport`** — `command`, `args`, `env` — launches an MCP server as a subprocess
- **`HttpMcpTransport`** — `url`, `headers` — connects via Streamable HTTP

`McpToolbox.connect()` is lazy and idempotent (called automatically by `get_tools()`). Uses `AsyncExitStack` to manage the transport + `ClientSession` lifecycle. `close()` tears it all down.

Each MCP tool is wrapped as a smagentic `Tool` with an async handler that calls `session.call_tool()`. MCP errors raise `RuntimeError`. Tool `inputSchema` maps directly to `Tool.parameters`.

YAML config uses `type: mcp` discriminator:
```yaml
toolboxes:
  filesystem:
    type: mcp
    transport:
      type: stdio
      command: npx
      args: [-y, "@modelcontextprotocol/server-filesystem", /tmp]
```

## SQLite store and migrations

**`SqliteTaskStore`** (`smagentic/store/sqlite.py`) persists tasks to a SQLite file via `aiosqlite`. Use as an async context manager or call `await store.open()` / `await store.close()` manually.

Schema migrations are defined in `_MIGRATIONS: list[tuple[int, str]]` — each entry is `(version, sql)`. A `_schema_version` table tracks the current version. On `open()`, any migration with version > current is applied in order. **Never modify existing entries — only append new ones.**

Current schema (`tasks` table): `task_id TEXT PRIMARY KEY`, `workflow_name TEXT`, `status TEXT`, `action_json TEXT`. Actions are round-tripped via `action.model_dump_json()` / `Action.model_validate(json.loads(...))`.

`status_from_action()` maps action types to status strings: `NextAction` → `"running"`, `PendingAction` → `"pending_input"`, `PermissionAction` → `"pending_permission"`, `StopAction` with exception → `"error"`, `StopAction` clean → `"success"`.

`MemoryTaskStore` is an in-memory `dict`-backed implementation used in tests.

`TaskStore.resolve_spawns(task_ids) -> dict[str, SpawnResult] | None` checks whether all spawned tasks have completed. Returns the results map if all are `StopAction`, or `None` if any are still running. Default implementation uses `get()` — subclasses can override for efficiency.

## AcpAgent and permissions

**`AcpAgent`** (`smagentic/agents/acp/acp_agent.py`) delegates to an external ACP process via `StdioAcpTransport`. `name` is required (validated). Tool calls use a text protocol: a preamble describes available tools, responses are parsed for `TOOL_CALL: name({"k": "v"})`. Tools with `return_to_workflow=True` exit back to the workflow immediately. `session.messages_sent_count` tracks offset so subsequent `call()` invocations only send new messages.

**Permission flow:** When the ACP process requests permission for a tool call, the transport translates it into a `PermissionPrompt` (a general `Content` subclass in `messages.py`, not ACP-specific) containing a `Permission` object and `tool_call_id`. `AcpAgent.call()` returns this normally in `AssistantMessage.content` — no exceptions are raised.

`AgentState` reads `PermissionPrompt` from the response content and returns a `PermissionAction` to the caller. Re-entry state (tool_call_id, allowed) is stored as an `AgentReentry` model in task context. On re-entry, `AgentState` deserializes it, restores the session (via `SessionCache` keyed by role), and calls `agent.resolve_permission()` to unblock the transport's pending future before resuming.

**Transport concurrency:** `StdioAcpTransport` multiplexes multiple sessions over a single ACP process connection. All per-session state is keyed by `session_id`:
- `_sessions: dict[str, Session]` — active sessions (for policy lookup in permission handler)
- `_prompt_tasks: dict[str, asyncio.Task]` — one in-flight `conn.prompt()` per session
- `_permission_queues: dict[str, asyncio.Queue[PermissionPrompt]]` — permission prompts route to the correct `run()` caller
- `_pending_permissions: dict[str, asyncio.Future[bool]]` — keyed by `tool_call_id` (globally unique)

`run()` races `_prompt_tasks[sid]` against `_permission_queues[sid].get()` via `asyncio.wait`. `_handle_permission` checks session policy first (auto-allow/deny), then falls through to creating a `Future`, enqueueing a `PermissionPrompt`, and awaiting the decision. `resolve_permission(tool_call_id, allowed)` fulfills the future.

**Permission policy:** `Session.permissions` is a `Permissions` object containing `Permission` subclasses (`ReadPermission`, `ExecutePermission`, `PathPermission`, etc.) each with `matches(requested: Permission) -> bool` and `allowed: bool`. `Permissions.test()` checks in reverse order (last match wins), returning `True`/`False`/`None` (no match → prompt interactively). `AgentState` merges scratch dir permissions, base state permissions, and `accumulated_permissions[role]` on each entry.

`permission_from_tool_call(kind, path?, command?)` returns a single maximally-specific `Permission`: `PathPermission` if path is known, `ExecutePermission` if execute kind, `KindPermission` otherwise.

**`AcpClient`** (`transport.py`) implements the ACP SDK `Client` interface. Text parts are accumulated per-session via `_parts: dict[str, list[str]]`. `reset(session_id)` / `collected(session_id)` manage per-session buffers. `request_permission` passes `session_id` through to the transport's handler.

## AgentState internals

**`AgentState`** (`smagentic/workflows/fsm/agent_state.py`) runs an agent loop until the transition tool is called. Key internal models:

- **`SessionCache`** — maps role → session_id in task context for ACP session reuse across state entries
- **`AgentReentry`** — `tool_call_id`, `allowed` — stashed in task context for permission continuity
- **`TransitionCall`** — dataclass returned by the transition tool: `to_state`, `message`, `context_updates`

Injected tools:
- **`transition`** — `return_to_workflow=True`, exits agent loop. Created by `make_transition_tool(available_states)`.
- **`spawn_workflow`** — normal tool (agent keeps running), created by `make_spawn_tool(workflows, task, spawned_steps)` when `RunnerContext` is available. Validates workflow name, creates initial step, records task ID.

Scratch dir permissions are injected via `_scratch_permissions(task, file_access)` which reads `ScratchDir` from context and generates `PathPermission` entries based on the state's `FileAccess` level.

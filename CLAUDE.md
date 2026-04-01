# smagentic — Claude Code guidance

## Project overview

`smagentic` is a library for composing LLM agents through structured workflows.

- **`smagentic/agent.py`** — `Agent` abstract base; `CommonAgent` is the LLM-backed default
- **`smagentic/acp_agent.py`** — `AcpAgent`: delegates to an external ACP server over HTTP; handles process spawning, TCP readiness polling, session management, and text-based tool call protocol
- **`smagentic/workflows/`** — base `Workflow`, concrete state machine implementation
- **`smagentic/runner.py`** — `Runner` executes workflows
- **`smagentic/tool.py`** — `Tool`; `tool` wraps callables; `return_to_workflow=True` exits the agent loop back to the workflow
- **`smagentic/messages.py`** — message/content types (`UserMessage`, `AssistantMessage`, `ToolMessage`, etc.)
- **`smagentic/toolbox.py`** — `Toolbox` / `CommonToolbox`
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

- **`PendingTaskStep`** — active, in-progress step. Has `get_context() -> dict` (from previous step) and `finalize(message, exception?, context_updates?) -> FinalizedTaskStep`.
- **`FinalizedTaskStep`** — completed step. Carries `message`, optional `exception` string, and `context: dict`. Has `next_task(next_state_name) -> PendingTaskStep` to advance.
- **`InitialTaskStep`** — a `FinalizedTaskStep` with `state_name=""`, created via `InitialTaskStep.create(workflow_name, message, context?)` to start a task.

All steps share: `task_id` (stable across steps), `step_id` (unique per step), `step` (counter), `workflow_name`, `state_name`, `maybe_previous`.

**`Action`** (`smagentic/actions.py`) is the return value from a workflow state, always carrying a `task` field:

- **`NextAction(task: PendingTaskStep)`** — continue to the next state
- **`PendingAction(task: PendingTaskStep, prompt: str, transitions: list[str])`** — pause and wait for user input with named transition options
- **`StopAction(task: FinalizedTaskStep)`** — terminal; workflow is done

`AnyAction = NextAction | PendingAction | StopAction` is the union type alias.

## SQLite store and migrations

**`SqliteTaskStore`** (`smagentic/store/sqlite.py`) persists tasks to a SQLite file via `aiosqlite`. Use as an async context manager or call `await store.open()` / `await store.close()` manually.

Schema migrations are defined in `_MIGRATIONS: list[tuple[int, str]]` — each entry is `(version, sql)`. A `_schema_version` table tracks the current version. On `open()`, any migration with version > current is applied in order. **Never modify existing entries — only append new ones.**

Current schema (`tasks` table): `task_id TEXT PRIMARY KEY`, `workflow_name TEXT`, `status TEXT`, `action_json TEXT`. Actions are round-tripped via `action.model_dump_json()` / `Action.model_validate(json.loads(...))`.

`status_from_action()` maps action types to status strings: `NextAction` → `"running"`, `PendingAction` → `"pending_input"`, `StopAction` with exception → `"error"`, `StopAction` clean → `"success"`.

`MemoryTaskStore` is an in-memory `dict`-backed implementation used in tests.

## AcpAgent details

- `acp_agent_name` defaults to `Agent.name` if not provided; raises `ValidationError` only if both are empty
- `startup_timeout` (default 30s) governs TCP readiness polling when `command` is set
- `_messages_sent_count` tracks message offset so subsequent `call()` invocations only send new messages (ACP session maintains history server-side)
- Tool calls use a text protocol: preamble describes tools, responses parsed for `TOOL_CALL: name({"k": "v"})`
- Tools with `return_to_workflow=True` exit back to the workflow immediately (even on error)

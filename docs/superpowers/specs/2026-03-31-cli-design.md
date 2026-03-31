# CLI Design — 2026-03-31

## Overview

A `smagentic` CLI entry point for interacting with a running smagentic server. Single file implementation (`smagentic/cli.py`) using argparse with the `set_defaults(func=handler)` pattern. `niquests` added as a production dependency for HTTP.

## Entry Point

Registered in `pyproject.toml`:

```toml
[project.scripts]
smagentic = "smagentic.cli:main"
```

`smagentic/server/__main__.py` is left unchanged — `python -m smagentic.server` continues to work.

The `host` subcommand does **not** delegate to `server.__main__.main()` (which would re-parse `sys.argv` and choke on the `host` token). Instead it registers its own subparser args and calls `create_app` + `uvicorn.run` directly.

## Commands

All client commands accept a global `--url` flag. Resolved in priority order:
1. `--url` flag
2. `SMAGENTIC_URL` environment variable
3. Default: `http://localhost:8000`

| Subcommand | Positional args | Flags | API call |
|---|---|---|---|
| `host` | `configs...` | `--host`, `--port`, `--db-path` | launches server (calls `create_app` + `uvicorn.run` directly) |
| `workflows` | — | — | `GET /workflows` |
| `workflow <name>` | `name` | — | `GET /workflows/{name}` |
| `tasks` | — | — | `GET /tasks` |
| `task <id>` | `id` | — | `GET /tasks/{id}` |
| `run <workflow> <message>` | `workflow`, `message` | `--context k=v` (repeatable) | builds `InitialTaskStep`, `POST /tasks` |
| `reply <task_id>` | `task_id` | `message` (optional positional), `--transition` | interactive or non-interactive reply to pending task |

## `run` command

Constructs an `InitialTaskStep` from `workflow_name`, `message`, and optional `--context` key=value pairs, then POSTs to `/tasks`. Prints the returned `task_id`.

```
$ smagentic run my-workflow "please summarise this document" --context file=doc.txt
task_id: a1b2c3d4
```

## `reply` command

Handles human-in-the-loop responses to `PendingAction` tasks.

**Non-interactive** (all args provided — suitable for scripting):
```
$ smagentic reply <task_id> "<message>" --transition <state>
```

**Interactive** (default when message/transition omitted):
```
$ smagentic reply <task_id>
Prompt: Which approach should I take?
Transitions: [1] refactor  [2] rewrite

Your reply: let's go with a refactor
Transition [1/2]: 1
Submitted → task abc123 step 3
```

**Behaviour rules:**
- If the fetched action is not a `PendingAction`, exit with a clear error message.
- If only one transition exists, auto-select it (no prompt, even in interactive mode).
- If multiple transitions and none specified, prompt the user to pick by number.
- `message` may be provided as a positional arg after `task_id` to skip that prompt.
- `--transition` may be provided to skip the transition prompt.

**Implementation flow:**
1. `GET /tasks/{task_id}` — deserialise as `AnyAction`
2. Assert it is a `PendingAction`; print `prompt` and `transitions`
3. Collect `message` and `transition` (interactively or from args)
4. Call `pending_task.finalize(message=message)` → `FinalizedTaskStep`
5. Call `finalized.next_task(transition)` → `PendingTaskStep`
6. `POST /tasks` with the new step; print confirmation

## Output

- List commands (`workflows`, `tasks`): plain text table using `rich.table.Table`
- Detail commands (`workflow`, `task`): JSON pretty-printed via `rich.print_json`
- Mutation commands (`run`, `reply`): single confirmation line
- Errors: print to stderr and exit non-zero

## Error handling

- HTTP errors: print status code + response body to stderr, exit 1
- `task` is not `PendingAction` when `reply` called: print current status to stderr, exit 1
- Unknown transition name in `--transition`: print available transitions, exit 1

## Dependencies

`niquests` added to `[project.dependencies]`. Used via its synchronous `Session` / top-level API (requests-compatible interface).

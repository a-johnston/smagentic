# smagentic — Claude Code guidance

`smagentic` is a coordinator: state-machine workflows whose agent nodes are ACP sessions of coding
harnesses in devbox containers, handing work to each other as VCS branches, run by a long-lived
daemon with a CLI client. Design: `docs/superpowers/specs/2026-11-28-smagentic-rewrite-design.md`.

## Commands

All Python tooling runs through `uv`. Never call `python`, `pytest`, `ruff`, or `ty` directly.

```bash
uv run pytest              # run tests
uv run pytest tests/foo.py # run a specific test file
uv run ruff check . --fix  # lint
uv run ruff format .       # format
uv run ty check .          # type check
uv run prek run --all-files  # all hooks (config in prek.toml)
SMAGENTIC_ACCEPTANCE=1 uv run pytest tests/acceptance -q -s  # real devbox harnesses; slow
```

Python ≥3.14 (3.15 must also pass). Annotations are deferred (PEP 649).

## Modules

- `task.py`: `Task`, the step chain (`PendingTaskStep`, `FinalizedTaskStep`, `InitialTaskStep`),
  `Revision` (source instance or `"host"`, branch name, commit) and
  `SpawnResult`. A step's `start` is what its node works from, `imports` are extra revisions
  (children's results), and `produced` is what it handed on. `next_step` carries
  `produced or start` forward.
- `actions.py`: `NextAction`, `PendingAction` (waiting at a user state), `StopAction`.
- `store/`: `TaskStore` (`MemoryTaskStore`, `SqliteTaskStore`) holds the last action per task
  and the `ContainerRecord`s keyed by `(task_id, environment, role)`. SQLite `_MIGRATIONS` are
  append-only.
- `agents.py`: `AgentSpec` (harness, model, effort).
- `environments/`: the `Environment` interface (acquire/release containers, `is_clean`,
  `resolve`, `export`, `import_revision`, `land`, `base`) and `DevboxEnvironment`, which runs one
  `devbox` CLI call per operation. Branches move container to container (`devbox sync --from`);
  only landing touches the host checkout (`project`). Released containers stay importable.
- `config.py`: `Config` (`agents`, `environments`, `workflows`; `include` and `modules`) and
  `validate_references`.
- `acp/`: `AcpSession` drives one harness process over ACP: no fs or terminal capabilities,
  bypass-permissions mode where offered, and model and effort via session config options
  (`choose_option`). A dying process raises `AcpSessionError` instead of hanging.
- `tools/`: `Tool.from_function`, plus `ToolServer`, a per-session MCP server (Streamable HTTP)
  bound to the environment's host address that rejects requests without that session's bearer
  token. `exits=True` tools (such as `transition`) are collected by `take_exits()`.
- `nodes.py`: `Nodes` owns containers and sessions per `ContainerKey`. It reuses a live container
  and session, replaces stale containers, `release_task` on stop, and `close()` keeps containers
  for the next daemon.
- `workflows/fsm/`: `StateMachineWorkflow` plus states. `AgentState` enters its node, imports
  start and imports, serves `transition`, `current_state` and `spawn_workflow`, prompts with
  `render_entry`, and re-prompts up to `MAX_HINTS` if the agent doesn't transition. Harnesses
  read the tool list once per session, and a session can span states that share a role, so tool
  schemas and descriptions never name states. `transition` (`control.py`) checks `to_state`, a
  clean tree and an existing branch through the environment, and hands off the branch unless it is
  the unchanged start. The other states are
  `UserState`, `MethodState` (callable gets a `MethodContext`; `land.land_latest` lands the
  latest produced revision onto the task's base) and `TerminalState`.
- `runner.py`: `Runner`/`Worker`. It resolves children before running a step that waits on them
  (their results go into context under `__spawn_results__`, their revisions into
  `step.imports`), and releases a task's containers when it stops.
- `context.py`: `AppContext` (workflows, agents, environments, store, runner, nodes), set
  globally with `use_app_context`. `run_workflow` submits a child task.
- `server/`: `create_app` (FastAPI daemon: loads configs, re-queues running tasks on start) and
  the routes (`/tasks`, `/tasks/{id}/reply`, `/tasks/{id}/nodes`, `/workflows`).
- `cli.py`: the `smagentic` client (`host`, `run --follow`, `tasks`, `task`, `reply`, `nodes`,
  `workflows`, `workflow`).

Polymorphic config uses `pydantic_magic.MagicModel`/`NamedMagicModel` (a `type` discriminator,
and `meta_from_key(":")` for `"type:name"` dict keys).

## Testing

- `pytest-asyncio` runs in auto mode; no markers needed.
- `tests/fakes/`: `FakeEnvironment` (each "container" is a git clone; discriminator `fake`) and
  `acp_agent.py`, a scripted ACP agent (`say`, `call` a tool over the session's MCP server,
  `shell`, `exit`) that logs what it received to `<script>.log.json`. `scripts.py` writes scripts
  and reads logs. End-to-end tests run a real `Runner` against these.
- `tests/environments/`: `DevboxEnvironment` against `fake_devbox.py`, which logs argv and answers
  with stdout recorded from devbox (`fixtures/`).
- `tests/acceptance/` is opt-in (`SMAGENTIC_ACCEPTANCE=1`). It runs the example workflow with real
  Pi and Claude in devbox, against a throwaway repo.

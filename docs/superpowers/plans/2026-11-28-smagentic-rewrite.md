# smagentic Rewrite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild smagentic as a coordinator: state-machine workflows whose agent nodes are ACP sessions of coding
harnesses in devbox containers, handing work to each other as VCS branches, run by a long-lived daemon with a CLI
client.

**Architecture:** A fresh core on the `rewrite` branch. Pieces are ported deliberately from `main` (`git show
main:<path>`), not kept in place:
- **Kept:** tasks and steps (with `Revision`s added), actions, the store, the runner with fork/join, the state machine,
  the server and the CLI.
- **New:** an `Environment` interface where `Agent` used to be; an ACP session driver; a per-session MCP tool server with
  bearer tokens; a node manager owning containers and sessions per (task, environment, role).

Tests run against a git-backed fake environment and a scripted fake ACP agent. The devbox environment is tested against
recorded CLI output.

**Tech Stack:** Python ≥3.14 (also 3.15), uv, pydantic 2 + pydantic-magic, `agent-client-protocol==1.0.0`,
`mcp==2.3.0`, FastAPI + uvicorn, aiosqlite, niquests, rich, pyyaml; pytest + pytest-asyncio (auto mode), ruff, ty,
prek.

**Spec:** `docs/superpowers/specs/2026-11-28-smagentic-rewrite-design.md`. Read it before starting; this plan argues
from it.

**Depends on:** `docs/superpowers/plans/2026-11-28-devbox-coordinator-support.md` (the devbox JSON contract), but only
for Task 13's recorded fixtures and Task 15's acceptance run. Tasks 1–12 and 14 can proceed first.

## Global Constraints

- `requires-python = ">=3.14"`. `uv sync` and `uv run pytest` must pass on both 3.14 and 3.15.
- All tooling runs through `uv run` (`pytest`, `ruff check . --fix`, `ruff format .`, `ty check .`, `prek run --all-files`). The hooks are in `prek.toml`.
- Line length 100 (ruff), `target-version = "py314"`, lint select `E,F,I,UP,B,SIM`, ignore `E501`.
- Polymorphic config and data use `pydantic_magic.MagicModel` / `NamedMagicModel` (type discriminator; `meta_from_key(":")` for `"type:name"` dict keys).
- ACP client capabilities never advertise `fs` or `terminal`.
- Every agent session's tool server is bound to the environment's host address and rejects any request without `Authorization: Bearer <that session's token>` (HTTP 401).
- Containers are keyed by `(task_id, environment, role)`. Child workflows are separate tasks with their own containers.
- `transition` succeeds only on a clean working tree with an existing branch. smagentic checks both through the environment and never trusts the agent's word.
- Model and effort come from ACP session config options (categories `model` and `thought_level`). A value that matches nothing fails the step, listing what's available.
- Agents run without permission prompts: each session is put in bypass mode where offered (mode id `bypassPermissions`), and any `session/request_permission` is allowed without being recorded.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`. Commit on `rewrite`; never on `main`.

## Review Focus

- **An agent ends its turn without calling `transition`.** It's re-prompted with a hint, up to `AgentState.MAX_HINTS = 3`, then the step fails with "did not transition" rather than looping. Owner: Task 12.
- **The ACP process exits mid-turn** (container stopped, `devbox acp` killed). The prompt raises `AcpSessionError` within the turn, the step fails, and nothing hangs. Owner: Task 7.
- **`transition` is called twice in one turn.** The second call returns a tool error ("already transitioned"), and only the first transition counts. Owner: Task 11.
- **A reviewer passes the branch it was given, unchanged.** No export happens, `produced` equals the incoming `start`, and review → approve still works. Owner: Task 11.
- **After a daemon restart, a persistent node's recorded container is gone** (removed by hand). Entering the node acquires a fresh container from the step's refs instead of failing on the stale id. Owner: Task 10.

---

### Task 1: Clear the old package; refresh dependencies

**Files:**
- Delete: everything under `smagentic/`, `tests/` and `examples/`, plus `smagentic.egg-info/`
- Create: `smagentic/__init__.py` (empty), `smagentic/util.py`, `tests/__init__.py`, `tests/test_util.py`
- Modify: `pyproject.toml`, `uv.lock`, `CLAUDE.md` (replace with a stub: project one-liner, the commands block, "see docs/superpowers/specs/2026-11-28-smagentic-rewrite-design.md"; Task 15 writes the real one)

**Interfaces:**
- Produces, ported from `main:smagentic/util.py` unchanged: `import_from_module(fqn, kind=object)`, `get_fqn(fn) -> str`, `format_exc(exc) -> str | None`, `uuid_str() -> str`, `merge(a, b)`, `load_file(path: Path) -> Any`. Drop `partition`, `to_json_str`, `to_snake` and the JSON encoder.

- [ ] **Step 1: Port the tests.** Port `main:tests/test_util.py` for the kept functions only.
- [ ] **Step 2: Rewrite `pyproject.toml`.**
  - Dependencies: `pydantic>=2.14`, `pydantic-magic>=0.1.0`, `aiosqlite>=0.22`, `pyyaml>=6.0.4`, `rich>=15.0`, `niquests>=3.21`, `agent-client-protocol==1.0.0`, `mcp==2.3.0`, `fastapi>=0.165`, `uvicorn[standard]>=0.55`.
  - Remove all optional extras.
  - Dev group: `pytest>=9.2`, `pytest-asyncio>=1.5`, `httpx>=0.29`, `ruff>=0.17`, `ty>=0.0.113`, `prek>=0.5`.
  - Keep the `[tool.*]` sections. Set `description = "A coordinator for workflows of containerized coding agents"`.
- [ ] **Step 3: Lock and verify on both Pythons.**
  - `uv lock && uv sync --python 3.14 && uv run pytest -q` → PASS (only `test_util`).
  - `UV_PROJECT_ENVIRONMENT=.venv-315 uv sync --python 3.15 && UV_PROJECT_ENVIRONMENT=.venv-315 uv run pytest -q` → PASS.
  - If 3.15 fails to build a dependency, stop and report which one. Don't pin older versions.
  - Delete `.venv-315` afterwards and recreate `.venv` on 3.14.
- [ ] **Step 4: Run the hooks.** `uv run prek run --all-files` → pass.
- [ ] **Step 5: Commit:** `Clear the old package for the rewrite; refresh dependencies`

### Task 2: Tasks, steps, revisions and actions

**Files:**
- Create: `smagentic/task.py`, `smagentic/actions.py`
- Test: `tests/test_task.py`

**Interfaces:**
- Produces:
  - `Revision(BaseModel, frozen=True)`: `source: str` (the environment instance it came from, or `"host"`), `name: str` (the branch in that source), `id: str` (the commit), `host: str | None = None` (the host branch it was exported as).
  - `SpawnResult(BaseModel)`: `workflow_name`, `status`, `last_message`, `produced: Revision | None = None`.
  - `TaskStep(MagicModel, abstract=True)`: `state_name`, `step_id` (uuid), `spawned_task_ids: list[str]`, `maybe_previous: FinalizedTaskStep | None`, `start: Revision | None = None`, `imports: list[Revision] = []`, and properties `previous` and `dependencies`, as on `main`.
  - `PendingTaskStep.finalize(message: str, exception: BaseException | None = None, produced: Revision | None = None) -> FinalizedTaskStep`.
  - `FinalizedTaskStep`: `message`, `exception: str | None`, `produced: Revision | None = None`. Its `next_step(state_name: str, *, start: Revision | None = None, imports: list[Revision] | None = None) -> PendingTaskStep` sets `start` to `start or self.produced or self.start`.
  - `InitialTaskStep(FinalizedTaskStep)`: `state_name: Literal[""]`.
  - `Task[T: TaskStep](MagicModel)`: `step`, `workflow_name`, `task_id`, `context: dict[str, Any]`, `base: Revision | None = None`, `parent_task_id: str | None = None`. Methods `update_context`, `with_step` (carries `base` and `parent_task_id`), `map_step`, `cast`, `create(workflow_name, message, context=None, base=None, parent_task_id=None) -> Task[InitialTaskStep]`, and `latest_produced() -> Revision | None`, which walks the chain from the current step back to the first non-`None` `produced`.
  - `actions.py` is ported as-is: `Action`, `NextAction`, `PendingAction(prompt, transitions)`, `StopAction`, `AnyAction`.

- [ ] **Step 1: Write the failing tests:**
  - `test_next_step_carries_produced_forward_as_start`: finalize with `produced=r1`, then `next_step("b").start == r1`.
  - `test_next_step_carries_start_when_nothing_produced`.
  - `test_explicit_start_and_imports_win`.
  - `test_latest_produced_walks_back_past_user_steps`: agent step produced `r1`, a user step with no produced, then `latest_produced() == r1`.
  - `test_task_round_trips_through_json_with_revisions`: `Task.model_validate_json(t.model_dump_json())` equals the original, step types included.
  - `test_with_step_keeps_base_and_parent`.
- [ ] **Step 2: Run** `uv run pytest tests/test_task.py -q` → FAIL (import error).
- [ ] **Step 3: Implement** `task.py` from `main:smagentic/task.py`: drop permissions and the `__smagentic_models__` helpers, add the above. Copy `actions.py`.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Port tasks and actions with VCS revisions`

### Task 3: Task store and container registry persistence

**Files:**
- Create: `smagentic/store/__init__.py`, `smagentic/store/store.py`, `smagentic/store/sqlite.py`
- Test: `tests/store/test_memory.py`, `tests/store/test_sqlite.py`, `tests/store/conftest.py` (both stores parametrized in a fixture)

**Interfaces:**
- Consumes: Task 2's `Action`, `Task`, `SpawnResult`.
- Produces:
  - `status_from_action(action) -> str`, as on `main`.
  - `ContainerRecord(BaseModel)`: `task_id`, `environment`, `role`, `instance`, `harness`, `workdir`.
  - `TaskStore(MagicModel, abstract=True)`:
    - async `update(action)`, `get(task_id)`, `list_all()`, `has(task_id)`, `resolve_spawns(task_ids) -> dict[str, SpawnResult] | None`. `SpawnResult.produced` comes from the child's `task.latest_produced()`.
    - Plus `put_container(record)` (upsert on `(task_id, environment, role)`), `get_container(task_id, environment, role) -> ContainerRecord | None`, `containers(task_id) -> list[ContainerRecord]` and `delete_containers(task_id)`.
  - `MemoryTaskStore` and `SqliteTaskStore(db_path)`. In `_MIGRATIONS` v1, `tasks` is as on `main` and `containers` has primary key `(task_id, environment, role)`.

- [ ] **Step 1: Write the failing tests**, parametrized over both stores:
  - update/get/list/has round trips.
  - `resolve_spawns` returns `None` while a child is `NextAction`, and results with `produced` once all children have stopped.
  - `put_container` upserts.
  - `delete_containers` removes only that task's records.
  - SQLite: reopening the file keeps the records, and migration v1 runs only once.
- [ ] **Step 2: Run** `uv run pytest tests/store -q` → FAIL.
- [ ] **Step 3: Implement** by porting `main:smagentic/store/*` and adding the container methods and table.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Port the task store; persist container records`

### Task 4: Config, agent specs and the environment interface

**Files:**
- Create: `smagentic/agents.py`, `smagentic/environments/__init__.py`, `smagentic/environments/environment.py`, `smagentic/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Produces:
  - `AgentSpec(BaseModel)`: `name: str = ""`, `harness: str`, `model: str | None = None`, `effort: str | None = None`.
  - `ContainerKey(NamedTuple)`: `task_id`, `environment`, `role`.
  - `EnvironmentError(RuntimeError)`.
  - `Environment(NamedMagicModel, abstract=True)`. `project: Path` (expanded with `~`) is the host checkout. Abstract async methods:
    - `acquire(key: ContainerKey, harness: str) -> ContainerRecord`
    - `is_alive(record) -> bool`
    - `acp_command(record) -> list[str]` (sync)
    - `host_address() -> str`
    - `is_clean(record) -> bool`
    - `resolve(record, branch: str) -> str` (commit id; raises `EnvironmentError` when missing)
    - `export(record, branch: str) -> Revision` (with `host` set)
    - `import_revision(record, revision: Revision) -> str` (the name it appears under in the container)
    - `land(revision: Revision, onto: str) -> str` (the landed commit)
    - `release(record) -> None`
    - `base() -> Revision` (the host checkout's current branch and commit, with `source="host"`)
  - `Config(MagicModel)`:
    - `agents: dict[str, AgentSpec]` (names filled from keys).
    - `environments: Annotated[dict[str, Environment], Environment.meta_from_key(":")]`.
    - `workflows: Annotated[dict[str, Workflow], Workflow.meta_from_key(":", update_key=True)]`.
    - `load(path)` ported from `main:smagentic/config.py` (`include`, `modules`).
    - `validate_references()` runs after load and raises `ValueError` for: an agent state naming an unknown agent or environment; states sharing a role with different agents or environments; environments whose `project` paths differ ("one project per config").

  Import `Workflow` lazily or use string annotations, so that `config.py` can be written before Task 8. The validation test uses a minimal stub workflow subclass defined in the test until Task 8 lands. Task 8 replaces the stub with the real `StateMachineWorkflow` in this test.

- [ ] **Step 1: Write the failing tests:**
  - Load a YAML with `agents`, `environments: {"fake:work": {project: ...}}` (a test `FakeEnvironment` type registered by the test module) and a workflow.
  - Agent names come from keys.
  - Includes merge.
  - Each `validate_references` error, by message: "unknown agent", "unknown environment", "role 'x' is shared by states with different agents", "one project per config".
- [ ] **Step 2: Run** `uv run pytest tests/test_config.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Add agent specs, the environment interface and config loading`

### Task 5: Git-backed fake environment (test infrastructure)

**Files:**
- Create: `tests/fakes/__init__.py`, `tests/fakes/environment.py`, `tests/fakes/git.py` (helpers: `init_repo(path) -> Path` with one commit on `main`, `commit_file(repo, name, text) -> str`)
- Test: `tests/fakes/test_environment.py`

**Interfaces:**
- Consumes: Task 4's `Environment`, `ContainerKey` and `EnvironmentError`; Task 3's `ContainerRecord`.
- Produces: `FakeEnvironment(Environment)`, discriminator `fake`.
  - Field `scripts: dict[str, str] = {}`: the script path per role, which `acp_command` gives to `tests/fakes/acp_agent.py` (Task 7) for `scripts[record.role]`.
  - Field `root: Path`: where clones go.
  - Methods:
    - `acquire` → `git clone <project> <root>/<instance>`, with `instance = f"fake-{n}"` and `workdir` equal to the clone path.
    - `acp_command` → `[sys.executable, "<repo>/tests/fakes/acp_agent.py", scripts[record.role]]`.
    - `host_address` → `"127.0.0.1"`.
    - `is_clean` → `git status --porcelain` is empty.
    - `resolve` → `git rev-parse --verify <b>^{commit}`.
    - `export` → `git -C <project> fetch <clone> <b>:refs/heads/<instance>/<b>`, returning `Revision(source=instance, name=b, id=…, host=f"{instance}/{b}")`.
    - `import_revision` → `git -C <clone> fetch <project> <host>:refs/heads/host/<host>`, returning `f"host/{revision.host}"`.
    - `land` → refuse unless the project has `onto` checked out and is clean, then rebase and fast-forward from the instance branch, aborting the rebase on conflict.
    - `release` → `shutil.rmtree(clone)`.
    - `is_alive` → the clone exists.
    - `base` → the project's current branch and HEAD.

- [ ] **Step 1: Write the contract tests.** In one test: acquire, commit in the clone, export, import into a second clone, land onto `main`. Then: `is_clean` is false with an uncommitted file; `resolve` of a missing branch raises `EnvironmentError`; `land` with the project on another branch raises; a conflicting land leaves the project clean.
- [ ] **Step 2: Run** `uv run pytest tests/fakes -q` → FAIL.
- [ ] **Step 3: Implement** with `asyncio.create_subprocess_exec("git", …)` through a small `_git(cwd, *args) -> str` helper that raises `EnvironmentError(stderr)` on a non-zero exit.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Add a git-backed fake environment for tests`

### Task 6: Control-tool model and the authenticated MCP tool server

**Files:**
- Create: `smagentic/tools/__init__.py`, `smagentic/tools/tool.py`, `smagentic/tools/server.py`
- Test: `tests/tools/test_tool.py`, `tests/tools/test_server.py`

**Interfaces:**
- Produces:
  - `Tool(BaseModel)`: `name`, `description`, `parameters: dict` (JSON Schema), `handler: Callable`, `exits: bool = False`.
  - `Tool.from_function(fn, *, name="", exits=False) -> Tool`, ported from `main:smagentic/tool.py` (Google-docstring parsing, schema via a temporary pydantic model, `anyOf`-null collapse). Drop permissions.
  - `ToolResult(BaseModel)`: `name`, `arguments: dict`, `result: Any`.
  - `ToolServer(bind_host: str, token: str)`, with async `start()`, a `url(advertise_host: str) -> str` property-like method, `set_tools(tools: list[Tool])`, `take_exits() -> list[ToolResult]` (returns the successful calls of `exits=True` tools since the last call, then clears them), and async `close()`.
    - It uses `mcp==2.3.0`'s low-level `mcp.server.lowlevel.server.Server(name, on_list_tools=…, on_call_tool=…)` with `mcp.server.streamable_http_manager.StreamableHTTPSessionManager(app=server, json_response=True)` mounted at `/mcp`, served by uvicorn on `(bind_host, port=0)`.
    - An ASGI wrapper returns 401 unless `Authorization == f"Bearer {token}"`.
    - A handler exception becomes an MCP tool error (`isError: true`) carrying the exception message.

- [ ] **Step 1: Write the failing tests:**
  - `from_function` gives the schema and required fields, and an `Enum` parameter's schema lists the enum's values (state names). Carry over the regression from `9d6845c`.
  - An MCP client (`mcp.client.streamable_http`) with the right token lists and calls a tool.
  - A missing or wrong token gets HTTP 401.
  - A handler raising `ValueError("nope")` returns `isError` with text `nope`, and `take_exits()` is empty.
  - An `exits=True` tool's successful call shows up exactly once in `take_exits()`.
- [ ] **Step 2: Run** `uv run pytest tests/tools -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Add control tools and an authenticated MCP tool server`

### Task 7: ACP session driver and a scripted fake ACP agent

**Files:**
- Create: `smagentic/acp/__init__.py`, `smagentic/acp/options.py`, `smagentic/acp/session.py`, `tests/fakes/acp_agent.py`
- Test: `tests/acp/test_options.py`, `tests/acp/test_session.py`

**Interfaces:**
- Produces:
  - `ConfigOptionError(ValueError)`.
  - `choose_option(options: list[schema.SessionConfigOptionSelect], category: str, wanted: str) -> tuple[str, str]`, returning `(config_id, value)`. It matches a value id first, then a display name. With no option of that category it raises `ConfigOptionError(f"harness offers no {category} option")`. With no matching value it raises `ConfigOptionError(f"{category} {wanted!r} not offered; available: …")`.
  - `AcpSessionError(RuntimeError)`.
  - `AcpSession`:
    - `async open(command: list[str], *, cwd: str, mcp_url: str, token: str, model: str | None, effort: str | None) -> AcpSession` (classmethod). It spawns with `acp.stdio.spawn_agent_process` and initializes with protocol version 1, `ClientCapabilities()` (no fs or terminal) and client info `smagentic`. It calls `new_session(cwd, mcp_servers=[HttpMcpServer(name="smagentic", url=mcp_url, headers=[HttpHeader(name="Authorization", value=f"Bearer {token}")])])`. It selects bypass mode: `set_session_mode("bypassPermissions")` if the response's `modes` offers it, else the `mode`-category config option value `bypassPermissions` if offered, else nothing. Then it applies `model` (category `model`) and `effort` (category `thought_level`) with `choose_option` and `set_config_option`.
    - `async prompt(text: str) -> str` returns the turn's concatenated `agent_message_chunk` text. It raises `AcpSessionError` if the process exits or the connection closes during the turn.
    - `async close()`.
  - The client side `_Client(acp.Client)`: `session_update` collects text per session, and `request_permission` returns the first `allow_once` or `allow_always` option. Every other `Client` method raises `RequestError.method_not_found`.
  - `tests/fakes/acp_agent.py <script.json>` is an ACP agent (`acp.run_agent`) driven by a JSON script. The script is a list of turns, each a list of actions: `{"say": text}`, `{"call": tool, "args": {...}}` (it calls smagentic's MCP server from `new_session`'s `mcpServers`, using its URL and headers), `{"shell": cmd}` (run in `cwd`), and `{"exit": code}`. It advertises config options `model` (values `m1`, `m2`) and `thought_level` (`low`, `high`), plus modes `default` and `bypassPermissions`. It records what it received (selected mode, config options, prompts) to `<script>.log.json`.

- [ ] **Step 1: Write the failing tests:**
  - `choose_option`: match by id, match by name, missing category, and an unknown value (the message lists the available values).
  - `AcpSession` against the fake agent: the log shows mode `bypassPermissions`, `model=m2` and `thought_level=high`, and `prompt` returns the `say` text.
  - `effort="max"` raises `ConfigOptionError`, listing `low, high`.
  - An `{"exit": 1}` action makes `prompt` raise `AcpSessionError` within 5 s (Review Focus).
  - A `call` with a bad token gets a tool error, and the agent logs it.
- [ ] **Step 2: Run** `uv run pytest tests/acp -q` → FAIL.
- [ ] **Step 3: Implement.** In `session.py`, race `conn.prompt(...)` against the child process's `wait()` with `asyncio.wait(FIRST_COMPLETED)`, so that a dead agent can't hang the turn.
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Add the ACP session driver and a scripted fake agent`

### Task 8: Workflow interface, state machine and non-agent states

**Files:**
- Create: `smagentic/workflows/__init__.py`, `smagentic/workflows/workflow.py`, `smagentic/workflows/fsm/__init__.py`, `smagentic/workflows/fsm/fsm.py`, `smagentic/workflows/fsm/states.py`, `smagentic/workflows/fsm/land.py`
- Test: `tests/workflows/test_fsm.py`; update `tests/test_config.py` to use `StateMachineWorkflow`

**Interfaces:**
- Consumes: Task 2 (tasks and actions) and Task 4 (`Environment`). It refers to `AppContext` only by annotation (`smagentic.context`, which Task 9 creates).
- Produces:
  - `Workflow(NamedMagicModel, abstract=True)`: `description`, `process_initial_step(step) -> PendingTaskStep`, `async process_step(task) -> Action`. The scratch directory goes.
  - `State(NamedMagicModel, abstract=True)`: `prompt`, `get_transitions()`, `async execute(task) -> Task`.
  - `TerminalState`, as on `main`.
  - `UserState`, as on `main`, including `apply_user_input(task, next_state, message)`.
  - `MethodContext(dataclass)`: `task`, `app: AppContext`, `environment: Environment | None`.
  - `MethodState`: `fn: str | Callable[[MethodContext], str | Awaitable[str]]`, `to_state`, `error_state = ""` and `environment: str | None = None`. The callable is awaited if it's a coroutine. On an exception it finalizes with `exception`, and `next_step(error_state)` sets the message to `str(exc)`.
  - `StateMachineWorkflow`, ported from `main` (transition validation, and actions from `execute`).
  - `land.py`: `async land_latest(ctx: MethodContext) -> str`. It lands `ctx.task.latest_produced()` onto `ctx.task.base.name` through `ctx.environment` and returns `f"Landed {rev.name} onto {base.name} at {commit[:12]}"`. It raises `ValueError` when there's no produced revision, no base or no environment.

- [ ] **Step 1: Write the failing tests:**
  - Port `main:tests/test_fsm.py` for method, user and terminal states and workflow routing, with the new `MethodState` signature (sync and async callables).
  - `land_latest` with the `FakeEnvironment` (Task 5): lands and returns the message; with the host on another branch, `MethodState` routes to `error_state` with the environment's message.
- [ ] **Step 2: Run** `uv run pytest tests/workflows tests/test_config.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Port the workflow interface and state machine; add land_latest`

### Task 9: App context, queue and runner with fork/join

**Files:**
- Create: `smagentic/context.py`, `smagentic/queue.py`, `smagentic/runner.py`
- Test: `tests/test_runner.py`, `tests/test_spawn.py`

**Interfaces:**
- Consumes: Tasks 2, 3, 4 and 8. It refers to Task 10's `Nodes` by annotation only.
- Produces:
  - `AppContext(dataclass)`:
    - Fields: `workflows`, `agents: dict[str, AgentSpec]`, `environments: dict[str, Environment]`, `store`, `runner`, `nodes: Nodes | None = None`.
    - `async run_workflow(workflow_name, message, *, parent_task: Task | None, base: Revision | None, context=None) -> str` submits a child with `parent_task_id`, and appends the child's id to `parent_task.step.spawned_task_ids` when a parent is given.
    - `create(*workflows, ...)`, `use_app_context`, `get_app_context` and `try_get_app_context`, ported from `main` without the scratch and permission parts.
  - The task context var (`TaskContext`) goes.
  - `StateQueue` and `MemoryStateQueue`, ported as-is.
  - `Runner` and `Worker`, ported from `main`, with two changes:
    1. When resolved spawn results arrive, the worker sets `task.step.imports` to the children's non-`None` `produced`, and puts the results in `task.context["__spawn_results__"]` (as on `main`).
    2. After a `StopAction`, the worker calls `await app.nodes.release_task(task_id)` if `app.nodes` is set, and `await app.store.delete_containers(task_id)`.

- [ ] **Step 1: Write the failing tests:**
  - Port `main:tests/test_runner.py` and `main:tests/test_spawn.py`, using `MethodState` workflows in place of agents.
  - A parent spawns two children whose steps produce revisions; the parent's next step has `imports` equal to those two revisions and runs only after both stop.
  - After a stop, a fake `nodes.release_task` was awaited with the task id.
- [ ] **Step 2: Run** `uv run pytest tests/test_runner.py tests/test_spawn.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Port the runner with fork/join imports and node release`

### Task 10: Node manager

**Files:**
- Create: `smagentic/nodes.py`
- Test: `tests/test_nodes.py`

**Interfaces:**
- Consumes: Task 3 (`ContainerRecord`, store container methods), Task 4 (`Environment`, `ContainerKey`, `AgentSpec`), Task 6 (`ToolServer`) and Task 7 (`AcpSession`).
- Produces:
  - `Node(dataclass)`: `key`, `record: ContainerRecord`, `environment: Environment`, `session: AcpSession`, `tools: ToolServer`, `new_conversation: bool`.
  - `Nodes(store, environments, *, open_session=AcpSession.open)`:
    - `async enter(key: ContainerKey, agent: AgentSpec, *, fresh: bool) -> Node`, in order:
      1. With `fresh`, close any live session, release, and forget the record.
      2. If the store has a record with the same harness and `environment.is_alive(record)`, reuse it. Otherwise acquire and `put_container`. A stale record is replaced (Review Focus).
      3. Reuse the live session if one exists. Otherwise start a `ToolServer(bind_host=await environment.host_address(), token=secrets.token_urlsafe(32))` and `open_session(environment.acp_command(record), cwd=record.workdir, mcp_url=tools.url(host), token=…, model=agent.model, effort=agent.effort)`, with `new_conversation=True`.
    - `async release_task(task_id)` closes that task's sessions and tool servers and releases its containers.
    - `async close()` closes every session and tool server but releases nothing, so containers survive a daemon restart.

- [ ] **Step 1: Write the failing tests** with `FakeEnvironment` and a fake `open_session` that records calls:
  - Entering the same key twice reuses the container and session (`new_conversation` is False the second time).
  - `fresh=True` gives a new instance and session.
  - Two roles give two containers.
  - After `close()` and a new `Nodes` on the same store, the same container is reused with a new conversation.
  - A recorded container removed behind its back (rmtree) gets a fresh container (Review Focus).
  - `release_task` releases only that task's containers.
- [ ] **Step 2: Run** `uv run pytest tests/test_nodes.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Add the node manager for containers and sessions`

### Task 11: Transition and spawn tools; node entry prompt

**Files:**
- Create: `smagentic/workflows/fsm/control.py`, `smagentic/workflows/fsm/prompts.py`
- Test: `tests/workflows/test_control.py`, `tests/workflows/test_prompts.py`

**Interfaces:**
- Consumes: Task 4 (`Environment`), Task 3 (`ContainerRecord`), Task 2 (`Revision`), Task 6 (`Tool`) and Task 10 (`Node`: `node.environment`, `node.record`).
- Produces:
  - `TransitionCall(dataclass)`: `to_state`, `message`, `produced: Revision`, `context_updates: dict`.
  - `make_transition_tool(states: list[str], node: Node, start: Revision | None, start_name: str | None) -> Tool` (`exits=True`). The handler `transition(to_state: <StrEnum of states>, branch: str, message: str, context_updates: dict | None = None)`:
    - rejects an unknown state;
    - rejects a second call in the same turn ("already transitioned");
    - raises `ValueError("working tree has uncommitted changes; commit them first")` if the tree isn't clean;
    - resolves the branch (and lets a missing one raise);
    - if `branch == start_name` and the commit equals `start.id`, uses `produced = start` with no export (Review Focus); otherwise exports.
  - `make_spawn_tool(spawn: Callable[[str, str, str | None], Awaitable[str]]) -> Tool`: `spawn_workflow(workflow_name: str, message: str, branch: str | None = None) -> str`.
  - `render_entry(state_prompt: str, *, task_message: str, incoming: str, start_name: str | None, start: Revision | None, imports: list[tuple[str, Revision]], spawn_results: dict[str, SpawnResult]) -> str`. It renders sections headed `## Task`, `## Message`, `## Start from` (name and short commit), `## Child results` and `## Instructions` (the state prompt). Empty sections are omitted. `## Instructions` always tells the agent to commit on a branch and call `transition` exactly once.

- [ ] **Step 1: Write the failing tests** with `FakeEnvironment`:
  - A clean committed branch transitions and exports, setting `produced.host`.
  - A dirty tree errors with "uncommitted".
  - A missing branch errors.
  - An unchanged start branch is not exported (counted by a spy on `export`).
  - A second call errors.
  - `render_entry` contains the expected headings and values, and omits empty ones.
- [ ] **Step 2: Run** `uv run pytest tests/workflows/test_control.py tests/workflows/test_prompts.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Add transition and spawn tools and the node entry prompt`

### Task 12: Agent state

**Files:**
- Create: `smagentic/workflows/fsm/agent_state.py`; export it from `smagentic/workflows/fsm/__init__.py`
- Test: `tests/workflows/test_agent_state.py`

**Interfaces:**
- Consumes: Tasks 8–11.
- Produces: `AgentState(State)`, with fields `agent: str`, `environment: str`, `transitions: list[str]`, `role: str | None = None` and `fresh: bool = False`, and `MAX_HINTS: ClassVar[int] = 3`. Its `execute(task)`:
  1. Gets `AppContext`, sets `key = ContainerKey(task.task_id, environment, role or state_name)`, and calls `node = await app.nodes.enter(key, app.agents[agent], fresh=fresh)`.
  2. Imports `task.step.start` (if it has a `host`) and each of `task.step.imports`, keeping the names.
  3. Sets the tools to `[transition, spawn]`. The spawn callable exports the named branch (or uses `start`) as the child's `base`, then calls `app.run_workflow(..., parent_task=task)`.
  4. Prompts with `render_entry(...)` and loops: no exit → re-prompt with `"You did not call transition. Commit your work and call transition exactly once."` up to `MAX_HINTS`, then raise `RuntimeError("agent did not transition")`.
  5. Returns `task.with_step(step.finalize(call.message, produced=call.produced).next_step(call.to_state)).update_context(**call.context_updates)`.

  On a new conversation for a re-entered persistent node, the full entry prompt is sent. On a continuing conversation, only `## Message` and `## Start from` are.

- [ ] **Step 1: Write the failing tests.** These are end to end with `FakeEnvironment`, the fake ACP agent and a `MemoryTaskStore`, running a real `Runner`:
  - implement → review → done: the implement script commits on `feat` and transitions; the review script transitions with `feat` unchanged. The final step chain records `produced` twice, with the same commit.
  - An agent that never transitions fails after 3 hints with "did not transition" (Review Focus).
  - Review sends the task back to implement, which re-enters the same container: the log shows one session and a second prompt.
  - A `fresh=True` re-entry gets a new container.
  - A model mismatch fails the step with the `ConfigOptionError` message.
  - The workflow with a user state pauses with `PendingAction`.
- [ ] **Step 2: Run** `uv run pytest tests/workflows/test_agent_state.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q` → PASS.
- [ ] **Step 5: Commit:** `Add the agent state`

### Task 13: Devbox environment

**Files:**
- Create: `smagentic/environments/devbox.py`, `tests/environments/fixtures/` (recorded stdout from the devbox plan's JSON contract)
- Test: `tests/environments/test_devbox.py`

**Interfaces:**
- Consumes: Task 4 and the devbox JSON contract (`docs/superpowers/plans/2026-11-28-devbox-coordinator-support.md`).
- Produces: `DevboxEnvironment(Environment)`, discriminator `devbox`.
  - Fields: `executable: str = "devbox"`, `allow_root: bool = False`, `no_config: bool = False`, `preset: str | None = None` (passed as `--environment`).
  - Each method runs one CLI call through `_run(*args) -> str` (`asyncio.create_subprocess_exec`, raising `EnvironmentError(stderr.strip())` on a non-zero exit):
    - `acquire`: `new <harness> --no-launch --project <project> [--allow-root] [--no-config] [--environment P] --json` → `ContainerRecord` from `id` and `workdir`.
    - `is_alive`: `ls --json`, the id is present and running.
    - `acp_command`: `[executable, "acp", instance]`.
    - `host_address`: `host-address --json` (cached).
    - `is_clean`: `exec <id> -- git status --porcelain` is empty.
    - `resolve`: `exec <id> -- git rev-parse --verify <b>^{commit}`.
    - `export`: `fetch <id> --json` → the entry whose `ref == f"refs/devbox/{id}/{b}"`. If its `branch` is null, raise `EnvironmentError("… has no commits beyond the host HEAD")`.
    - `import_revision`: `sync <id> -b <revision.host>` → `f"host/{revision.host}"`.
    - `land`: `land <revision.source> <revision.name> --no-sync --onto <onto> --json` → `rebased`.
    - `release`: `rm <id>`.
    - `base`: host `git -C <project> symbolic-ref --short HEAD` and `rev-parse HEAD`.

- [ ] **Step 1: Write the failing tests** with `executable` pointing at a fake script (`tests/environments/fake_devbox.py`) that records argv and prints the fixture chosen by subcommand. For each method, assert the exact argv and the parsed result. A non-zero exit raises `EnvironmentError` with the stderr text. `export` with `branch: null` raises.
- [ ] **Step 2: Run** `uv run pytest tests/environments -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit:** `Add the devbox environment`

### Task 14: Daemon and CLI client

**Files:**
- Create: `smagentic/server/__init__.py`, `smagentic/server/app.py`, `smagentic/server/routes.py`, `smagentic/cli.py`; `[project.scripts] smagentic = "smagentic.cli:main"`
- Test: `tests/test_server.py`, `tests/test_cli.py`

**Interfaces:**
- Consumes: everything above.
- Produces:
  - `create_app(config_paths: list[Path], db_path: Path | None) -> FastAPI`. It loads the configs, rejects duplicate workflow names, and runs `validate_references`. In its lifespan it opens the store, builds `Nodes`, starts the runner inside `use_app_context`, re-queues stored `NextAction` tasks, collects actions into the store, and on shutdown calls `nodes.close()`.
  - Routes, ported from `main:smagentic/server/routes.py` without `/permissions`:
    - `POST /tasks` (submit or continue, `overwrite`). New tasks get `base = await env.base()` from the first agent state's environment.
    - `GET /tasks`, `GET /tasks/{id}`.
    - `POST /tasks/{id}/reply` with `{transition: str | None, message: str}`, which applies `UserState.apply_user_input` to a `PendingAction` task; 409 if the task isn't pending.
    - `GET /tasks/{id}/nodes` returns `ContainerRecord`s.
    - `GET /workflows`, `GET /workflows/{name}`.
  - CLI (`argparse`, `niquests`, `rich`), ported from `main:smagentic/cli.py`:
    - `host <configs…> [--host --port --db-path]`
    - `run <workflow> <message> [--context K=V] [--follow]` (polls `GET /tasks/{id}` and prints each new step until pending or stopped)
    - `tasks`, `task <id>`, `reply <id> [message] [--transition]` (interactive when the message is omitted, as on `main`)
    - `nodes <id>` (instance, role and harness, with a `devbox fork`/`attach` hint)
    - `workflows`, `workflow <name>`

    `--url`/`$SMAGENTIC_URL` as on `main`.

- [ ] **Step 1: Write the failing tests.** Port `main:tests/test_server.py` and `main:tests/test_cli.py` (httpx `ASGITransport` and a monkeypatched `niquests`) for these routes and commands, using `MethodState` and `UserState` workflows. Add `reply` → continue, a 409 when not pending, `nodes` listing, and a restart re-queuing a stored `NextAction`.
- [ ] **Step 2: Run** `uv run pytest tests/test_server.py tests/test_cli.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `uv run pytest -q` and `uv run prek run --all-files` → pass.
- [ ] **Step 5: Commit:** `Add the daemon and CLI client`

### Task 15: MVP workflow, acceptance run and docs

**Files:**
- Create: `examples/implement_review_approve.yaml`, `tests/acceptance/test_mvp.py` (skipped unless `SMAGENTIC_ACCEPTANCE=1`)
- Modify: `CLAUDE.md` (rewritten for the new architecture), `README.md`

**Interfaces:**
- Consumes: everything. Requires the devbox plan landed.
- Produces:
  - `examples/implement_review_approve.yaml`:
    - `agents.implementer = {harness: pi, model: <Pi's GPT 6.2 Sol value id>, effort: high}` and `agents.reviewer = {harness: claude, model: <claude-agent-acp's Opus 5.5 value id>, effort: high}`. Check both value ids against each harness's `configOptions` (Task 7's driver logs them) and write the real ids.
    - `environments: {"devbox:work": {project: "${PROJECT}"}}`. Resolve `${PROJECT}` from the environment when the config loads, or document passing the path; the builder chooses.
    - States: `agent:implement` → `[review]`; `agent:review` → `[implement, approve]`; `user:approve` → `[land, implement]`; `method:land` (`fn: smagentic.workflows.fsm.land.land_latest`, `environment: work`, `to_state: done`, `error_state: approve`); `terminal:done`.

- [ ] **Step 1: Write the acceptance test.** It starts `create_app` with the example and a temporary SQLite store, against a throwaway git repo created as `PROJECT` with a one-line task ("add a `hello()` function to hello.py that returns 'hello'"). It submits, waits for `PendingAction` at `approve`, replies `land`, and waits for `StopAction`. It asserts that the repo's `main` contains `hello.py` with `hello`, and that `GET /tasks/{id}/nodes` is empty after the stop. Run it by hand: `SMAGENTIC_ACCEPTANCE=1 uv run pytest tests/acceptance -q -s` → PASS.
- [ ] **Step 2: Rewrite `CLAUDE.md`**: overview of the modules created here, the commands, the testing notes (fakes, acceptance opt-in), and the design doc link. Update the `README.md` quickstart (`smagentic host examples/…`, `smagentic run`, `smagentic reply`).
- [ ] **Step 3: Run** `uv run prek run --all-files` and `uv run pytest -q` → pass.
- [ ] **Step 4: Commit:** `Add the MVP workflow, acceptance test and docs`

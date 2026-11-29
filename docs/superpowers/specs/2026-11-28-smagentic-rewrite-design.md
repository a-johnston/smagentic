# smagentic rewrite: a coordinator for containerized agents

Status: implemented on branch `rewrite` · 2026-11-28, revised 2026-11-29 after review

## Intent

smagentic is a personal project about agent *control flow*: what happens when work is structured as an explicit
workflow of coarse agent nodes instead of one open-ended user/assistant conversation. The first version shipped its own
agent loop, model providers, toolsets and an in-process permission system. The interesting part was never the loop. It
was the workflow, and the rule that a node can delegate to child workflows but cannot change its own graph.

The rewrite makes smagentic a **coordinator only**. Each agent node is a session of an existing coding harness (Claude
Code, Pi) running in a disposable container managed by [devbox](../../../../devbox), and driven over the Agent Client
Protocol (ACP). Isolation and permissions belong to the container, not to smagentic. Work moves between nodes as **VCS
branches**, not as summaries written by the agents.

The question smagentic should help answer: whether separate environments under a coordinator buy something that one
agent with in-process subagents does not. Examples are trust separation (the reviewer is not the implementer),
capability separation (which credentials and tools a node gets), mixing models, and durable human gates.

## Done for v1 (the MVP)

A workflow that crosses harnesses, run end to end through the daemon:

1. **implement**: Pi with GPT 6.2 Sol implements a task in its own container and ends on a named, clean branch.
2. **review**: Claude Code with Opus 5.5 gets that branch in a separate container, then sends feedback back to
   **implement** or passes it on to **approve**.
3. **approve**: the user approves the branch or sends it back to implement with feedback.
4. **land**: a script step lands the approved branch onto its base. It fails cleanly if the host repo is dirty or the
   branch cannot land cleanly.

This does not exercise everything in the design (for example spawning), but those parts still ship with tests.

## Goals

- An abstract workflow interface, with the state machine as its one concrete implementation and task steps as the
  shared data model.
- A pluggable **environment** interface that sits roughly where `Agent` used to. devbox is its first implementation,
  and smagentic never imports or assumes devbox elsewhere.
- Agent nodes as ACP sessions in containers keyed by (task, environment, role).
- Branch-based handoff with VCS refs recorded on every step. The data model is VCS-neutral; git is the only
  implementation.
- Fork/join sub-workflows: a node spawns children, and the next step waits until all of them finish.
- A long-lived daemon that owns tasks, the store and the ACP processes, plus a short-lived CLI client.
- Model and effort chosen per agent node.
- **Healing a failed run** (kept from the old design; not needed for the MVP, but the design must not rule it out):
  fix the config and resume a task from its last good step (see Healing).

## Non-goals (v1)

- An agent loop, model providers or toolsets of smagentic's own. All of these are deleted.
- In-process permission rules. The container is the boundary.
- Proxying third-party MCP servers to agents. The design leaves room for it (see Tools), but v1 serves only
  smagentic's own control tools.
- Injecting MCP servers to run inside a container. Tools that run in the container belong to the project image and
  the harness's own config.
- Shared containers between roles, and shared filesystems between harnesses.
- A way to run agents without a container (on the host). Tests use fakes instead.
- Resuming an ACP conversation after the daemon restarts (see Daemon restart).
- Compatibility with v1 data, configs or APIs. Nothing depends on them.

## Anti-goals

- **Swarms and freeform peer messaging.** Long-lived peers coordinating through mailboxes or a shared board do not fit
  the step model, and representing them would give up what the step model provides: an auditable transition record,
  durable pause and resume, human gates at known points, and nodes that cannot edit their own graph. A harness that runs
  its own team or subagents inside a node is fine. smagentic only sees the branch that comes out ("structure at the
  top, freedom at the leaves").
- **Inbox/outbox messaging between running tasks.** Fork/join covers v1's parallelism.
- **Abstracting ACP.** ACP is the agent protocol, used directly. devbox already depends on it (`devbox acp`,
  `acp_command`).
- **smagentic deciding how work lands.** Landing is just a step in a particular workflow.

## Constraints

- Python 3.14+ (`requires-python >= 3.14`), and it must also install and run on 3.15. Dependencies get refreshed,
  not pinned back.
- `uv` for all tooling. Hooks: ruff, ruff format, ty (prek).
- pydantic and pydantic-magic (`MagicModel`, `NamedMagicModel`) for polymorphic config and data, as today.
- ACP v1 (stable). Model and effort use ACP **session config options** (`configOptions` on `session/new`, categories
  `model` and `thought_level`, set with `session/set_config_option`).
- devbox (sibling repo) provides, as of `7e7e908`:
  - `devbox new <harness> --no-launch`
  - `devbox acp <id>` (ACP on stdio, with harness secrets forwarded only to that process)
  - `devbox exec <id> [--] cmd…`
  - `fetch`, `sync`, `land` and `rm`
  - Claude via `claude-agent-acp`, and Pi via devbox's own `devbox-pi --acp`, which registers ACP `mcpServers` with
    `direct` exposure.
- Agents in containers reach smagentic's tool server over HTTP on an address the environment provides. On Apple
  `container` that is the bridge gateway, `192.168.64.1`.

## Approaches considered

| | Approach | Trade-off |
|---|---|---|
| A | Refactor in place, step by step | History stays continuous and the code keeps working, but old abstractions (`Agent.call`'s message lists, the global `_SESSION_CACHE`, contexts built for in-process agents) leak into the new design, and much of the effort goes into keeping doomed tests passing. |
| **B** | **Fresh core on the `rewrite` branch, porting pieces deliberately** | The design follows this spec and every ported piece gets tests as it lands. More has to exist before anything runs end to end. **Chosen.** |
| C | Get the MVP running in the foreground first, then extract a daemon | Proves the cross-harness path earliest, but the daemon boundary gets retrofitted and in-process shortcuts leak into the core. |

**B** is built in this order: (1) core, state machine, devbox environment and ACP driver, tested with fakes; (2) daemon
and CLI client; (3) the MVP workflow as the acceptance test. The rewrite happens in place in this repo (not a new
folder). No tag marks the old code.

For container sharing, the user considered one container per task (simple, but separation comes only from prompts),
one per node, and named environments. They chose **strict containers keyed by (task, environment, role)** as the only
mode. Sharing a role already means sharing a conversation, and devbox makes shared filesystems awkward, especially
between harnesses.

For model selection: passing model and effort through devbox launch flags would fix them per container and need
plumbing for each harness. **ACP session config options** were chosen instead: they work per session and the same
way for every harness.

## Design

### Workflows and task steps (ported and adapted)

- `Workflow` (abstract `NamedMagicModel`) keeps `process_initial_step(step) -> PendingTaskStep` and
  `async process_step(task) -> Action`.
- `StateMachineWorkflow` stays the concrete implementation: `initial_state`, `states`, and validation of the
  transitions.
- The models keep their shape: `Task[T]`, `TaskStep`, `PendingTaskStep`, `FinalizedTaskStep` (with a `message` and an
  optional `exception`) and `InitialTaskStep`, with steps chained through `maybe_previous`. These are removed:
  - `role_permissions` and permissions,
  - scratch directories (`scratch_base`, `FileAccess`),
  - the `__smagentic_models__` context helpers, unless the builder finds a remaining use.
- Actions: `NextAction`, `PendingAction(prompt, transitions)` and `StopAction`, as today.
- New on steps: **VCS refs**.
  - A finalized agent step records `produced: Revision | None`, the branch and commit it handed off.
  - A pending step records `start: Revision | None`, what the next node starts from.
  - The task records `base: Revision`: the host branch and commit it started from, which is also where landing goes.
  - `Revision` is VCS-neutral: `source` (where it lives, for example an environment instance), `name` (the branch) and
    `id` (the commit). Git is the only implementation.

### Environments (new; replaces `Agent`)

`Environment` is an abstract `NamedMagicModel`, configured at the top level under `environments:`. It describes
*where* agents run: a project checkout on the host plus provider options. devbox is the first type:

```yaml
environments:
  devbox:work:
    project: ~/code/some-project   # host checkout: hub for every branch, and where landing goes
    options: { allow_root: false, no_config: false, environment: null }   # devbox `new` options
```

*(Builder's call.)* All environments used by a workflow, and by any workflow it can spawn, must share one host
project. This is checked when the config loads. Mixing projects would need `base`, export, import and land tracked
per project, which v1 doesn't need.

The interface the core needs, roughly. Exact names are the builder's:

- **acquire** a container for a key (task, environment, role) and a harness. If the key already has a container, it is
  reused, unless the node is `fresh`.
  - devbox: `devbox new <harness> --no-launch --project …`.
- **ACP command**: the argv that serves ACP on stdio for an acquired container.
  - devbox: `["devbox", "acp", <id>]`.
- **workdir**: the container's working directory, sent as the ACP session's `cwd`.
- **host address**: an address the container can reach the host on, for the tool server.
- **inspect**: whether the working tree is clean, and which commit a branch resolves to. smagentic checks both itself
  and never trusts the agent's claims.
  - devbox: `exec` plus `git status --porcelain` and `git rev-parse`.
- **export** a local branch of a container: the `Revision` naming its current commit in that container. Nothing is
  copied. Other containers import it straight from this one's clone, which outlives the container. Only a local
  branch can be exported (not `HEAD`, a commit or an imported name), because importers and landing name it.
  - devbox: `git rev-parse refs/heads/<branch>` through `exec`.
  - *(Changed during the build: the first version fetched every hand-off to the host as `<instance>/<branch>`.
    Moving branches container to container leaves the host checkout alone until landing.)*
- **import** a revision (another container's branch, or a host branch) into a container at exactly its commit, and
  report the name it appears under.
  - devbox: `sync --from <instance> -b <branch>` (appears as remote-tracking `host/<short-id>/<branch>`), or
    `sync -b <host-branch>` (appears as `host/<branch>`), pinned to the handed-off commit if the branch moved on.
- **land** a revision onto a host branch, failing when the host repo is dirty or the branch cannot land cleanly.
  - devbox: `land --no-sync --onto <base branch>` (see devbox changes). v1 assumes that when the land step runs, the
    host checkout has the task's base branch checked out and is clean. Otherwise the step fails with a clear message,
    and the user can fix it and approve again. Other operations don't depend on what's checked out, because smagentic
    always imports explicit refs, and a branch the node didn't change never needs exporting.
- **release** every container of a task when the task finishes successfully. A task that fails or is cancelled keeps
  its containers (its sessions end), to look into or resume in, until a rerun succeeds or the user releases them.
  - devbox: `rm`. Saved state and sessions stay until `devbox cleanup`.
- A recorded container that has gone or stopped (devbox has no `start`) is replaced: the node gets a new container set
  up from its start revision, and its prompt says what happened.

The devbox implementation calls the **devbox CLI** (subprocesses). It does not import devbox as a library, so the
boundary stays an API. devbox gains machine-readable output where smagentic needs to parse results (see devbox
changes).

### Agents and agent nodes

Top-level `agents:` become plain specs of *who* runs, with no behavior:

```yaml
agents:
  implementer: { harness: pi, model: "openai/gpt-6.2-sol", effort: high }
  reviewer:    { harness: claude, model: "claude-opus-5-5", effort: high }
```

An agent state names an agent, an environment, a prompt and its transitions:

```yaml
agent:implement:
  agent: implementer
  environment: work
  prompt: |
    Implement the task. Commit your work on a branch, then call transition(to_state="review", branch=<name>, message=…).
  transitions: [review]
  fresh: false     # default: re-entry reuses the container, working tree and conversation
```

- **Role** defaults to the state name, as today. A state can set `role` to share one with another state. States that
  share a role must use the same agent and environment (checked when the config loads), because they share a container
  and a conversation.
- **Container key**: (task, environment, role). Child workflows are separate tasks, so they always get their own
  containers.
- **fresh: true** gives each entry a new container and a new conversation, starting from the refs handed to it.
- **Entering a node**, in order:
  1. acquire (or reuse) its container,
  2. import the step's `start` revision into it,
  3. open or reuse its ACP session,
  4. send a prompt with the state's prompt, the incoming message, the ref and commit to start from, the original task
     message, and any child workflow results.
- **Model and effort**:
  - After `session/new`, smagentic finds the session config options with category `model` and `thought_level` and
    sets the agent's values.
  - Values match an option's value id first, then its display name.
  - A value the harness doesn't offer fails the step with the available values listed. It never falls back silently.
  - If an agent sets `model` or `effort` but the harness lists no option of that category, the step fails the same way.
- **Permissions**: the container is the boundary, so agents run without permission prompts. Pi has none. Claude's
  adapter manages its own permission mode (it ignores devbox's `--dangerously-skip-permissions`), so when a session
  opens smagentic selects bypass mode, through the `mode` config option or `session/set_mode` (`bypassPermissions`).
  If an adapter still sends `session/request_permission`, it is allowed. No record is kept.
- **ACP client capabilities**: never advertise `fs` or `terminal`. Those handlers would run on the host. Remove
  `AcpClient`'s host-side implementations.

### Handoff and control tools

Each ACP session gets the control tools from a per-session MCP server (Streamable HTTP) hosted by the daemon. The
server is bound to the environment's host address and requires a **per-session bearer token** (passed in the ACP
`mcpServers` entry's headers). Any other caller is rejected.

- `transition(to_state, branch, message, context_updates?)` exits the node.
  - smagentic checks that `to_state` is an allowed transition, that the working tree is **clean**, and that `branch`
    is a local branch of the container. It then resolves the branch's commit and exports it.
  - Any failure comes back to the agent as a tool error, so it can commit and retry.
  - A node that changed nothing names the branch it was given.
  - The finalized step records `produced`, and the next pending step gets it as `start`.
- `spawn_workflow(workflow_name, message, branch?)` queues a child task, as today.
  - The child's `base` is the named branch (exported first), or else the parent node's `start`.
  - Children are queued as soon as they're spawned, and run as workers become free. The parent's next step, whatever
    its kind (a user state too), waits until all of them finish. The children are recorded on the parent's stored step
    when spawned, so a step re-run after a restart still waits for them, and is told not to spawn them again.
  - Each child's `SpawnResult` gains the child's final `produced` revision, alongside its status and last message.
  - *(Builder's call.)* When the children finish, the parent's next node gets every child's `produced` revision imported
    into its container, as well as its own `start`, so it can merge or compare them. The prompt lists them. A pending
    step therefore carries `start` plus `imports: list[Revision]` and `spawn_results`. A user state passes both on to
    the step after it.
- The `enum` bug fixed in `9d6845c` (state names as values) carries over, with its regression test.

### Non-agent states

- **user**: as today. Pauses with a `PendingAction`, and the user's choice and message become the next step.
- **method**: changes signature. The callable receives the task and a context that gives access to the environments,
  and returns a message. This is what the MVP's land step uses: it lands the latest `produced` revision onto the
  task's `base` branch through the environment. On failure, `error_state` (the MVP routes it back to **approve**)
  carries the error message.
- **terminal**: as today. When a task stops successfully, its containers are released (see release).

### Runner, store, daemon and client

- **Runner and workers** port with their current fork/join behavior: a task blocked on children is set aside, and is
  queued again when a child stops. The runner and its contexts make no assumption that agents are in-process. The
  global `_SESSION_CACHE` goes: ACP sessions and containers are tracked per task in a registry the daemon owns, and
  the store keeps enough to find containers again (environment instance ids per container key).
  - The daemon runs `--workers` steps at once (default 1), across tasks and children. Every action, including a step
    the user finalizes by hand, is recorded through one runner path, so stops always release (or keep) containers and
    wake waiting parents.
  - A task can be **cancelled** while running, queued, waiting for children or waiting for the user. Its step is
    finalized as an error, so it keeps its containers. An agent state's optional `timeout` fails the step the same way.
- **Store**: SQLite, with the last action per task (step chains embedded, as today). Migrations restart from version 1
  (no old data to keep). `MemoryTaskStore` stays for tests.
- **Daemon** (`smagentic host`): FastAPI, as today. It owns the runner, store, ACP processes and tool servers.
  - Routes: submit a task, list and get tasks, reply to a pending task, cancel a task, list and release a task's
    containers, list and get workflows. Routes only use the abstract `Workflow` (`apply_reply`, `environment_names`),
    never state machine internals.
  - The `/permissions` routes go.
- **CLI client**: short-lived. `run` (submit and follow), `tasks`, `task`, `reply`, `cancel`, `nodes` (a task's
  containers, so the user can `devbox fork` or inspect them), `release`, `workflows`.
- **Daemon restart**: tasks resume from the store. Running steps are queued again. Agent nodes are entered again in
  their existing containers, with the working tree intact, but start a **new** ACP conversation that is re-sent the
  step's prompt and incoming message. Resuming the old conversation (ACP `session/load`) is a later improvement.

### Healing (after the MVP; the design keeps it possible)

A run that fails can be fixed and resumed instead of started over. For example, a node reached late has a `model`
the harness doesn't offer. Today's server already accepts a submitted task whose step chain continues the stored one
(`_continues_existing_task`). The rewrite keeps this:

- The daemon can load an updated config: changed workflows, agents and environments.
- A task can be resubmitted from a chosen finalized step, by default the last good one before the failure. The
  next pending step is built from that step under the new config. The chain before it, and its recorded revisions,
  are kept.
- Containers and sessions follow the container key. If a role's agent still uses the same harness and environment,
  its container (and, for persistent nodes, its conversation) is reused, and changed model or effort is applied
  through config options when the node is next entered. If the harness or environment changed, the role gets a new
  container that starts from the step's recorded refs.
- The checks that run on a new submission (allowed transitions, known states, role consistency) run against the new
  config before the task resumes.

For the MVP, it's enough that nothing prevents this: steps stay self-describing, revisions are recorded on steps,
and the container registry is keyed so that it can be looked up again.

### Tools (placement)

1. **Native** tools, from the harness's own config and the project image, run in the container. This is the default
   for everything local.
2. **Proxied** tools are served by the daemon over the per-session tool server: in v1 only `transition` and
   `spawn_workflow`. Later this is where third-party MCP servers go, with smagentic holding their auth so the
   container never sees it, granted per agent. The interface keeps room for that.
3. **Injected** local MCP servers (stdio entries started inside the container) are out of scope.

When ACP's MCP-over-ACP RFD (`type: "acp"`, `mcp/message`) is implemented by the harness adapters, proxied tools can
move onto the ACP connection and drop the HTTP and token path.

### Deleted

These go: `agents/` (`CommonAgent`, `AcpAgent`'s text preamble and tool-call parsing, and the host-side fs and terminal
handlers), `providers/`, `toolboxes/` (MCP, LSP, file access), `code.py`, `permissions.py`, the scratch-directory
machinery, `optional.py`, and the optional extras `anthropic`, `ollama`, `lsp`, `mcp` and `acp` (`mcp` and `acp`
become core dependencies). `Tool` is slimmed down to what the control tools need (a function to a JSON schema, served
over MCP). `messages.py` is reduced to whatever the ACP driver still uses, if anything.

### devbox changes (in scope)

- **Machine-readable output** for the commands the environment parses: at least `new` (the created id), `fetch`
  (refs and commits) and `land` (result or failure reason). For example `--json`.
- **`land --onto <branch>`** refuses unless that branch is the one checked out and the tree is clean. When run
  non-interactively, a conflicting rebase is **aborted** instead of left in progress, so a failed land never leaves the
  host checkout busy.
- **Follow-up (B, not needed for v1):** make devbox's host-side git independent of whatever is checked out. An option
  names the host branch or ref to use in place of the current checkout: for `new` (what to clone), `fetch` and
  `review` (what to compare against) and `land` (what to land onto). If the target branch isn't checked out anywhere,
  `land` updates it directly. If it's checked out in a worktree, it keeps today's checks and fails if that tree is
  dirty. Once this exists, the devbox environment passes the task's base explicitly and the v1 assumption above goes.
  (The name `--from` is already used by `devbox fork --from {instance,host}`, so B needs a different flag name or a
  compatible meaning.)
- **Host address**: a way to get, for a running instance, the address the guest reaches the host on, for each
  backend (Apple: the bridge gateway; Podman: the equivalent).
- **Pi ACP config options**: `devbox-pi --acp` advertises `model` (Pi's available models) and `thought_level` (the
  session's thinking levels) and implements `session/set_config_option` (`setModel`, `setThinkingLevel`).
- **Claude ACP sessions get devbox's instructions** (`environment.md`), as Pi's already do. The mechanism is the
  builder's choice, for example injecting `systemPrompt.append` on `session/new` in a small wrapper.
- `claude-agent-acp@0.113.0` (the version devbox pins) exposes `model` and `thought_level` config options
  (`session-config-options.js`, `session-effort.js`). Check during the build which value ids it offers, so the MVP
  config names real values.

## Testing

- Unit tests for each ported or new piece: task, step and revision models, the state machine, user, method and
  terminal states, store and migrations, runner fork/join, and config loading and validation (role, agent and
  environment checks).
- A **fake environment** and a **fake ACP agent** (a small scripted ACP agent process, or an in-process equivalent)
  for agent-state tests: entering a node, prompting, config options (match, mismatch, absent), permission auto-allow,
  `transition` with a clean or dirty tree and a missing branch, a token rejected by the tool server, spawn and join,
  and re-entry in persistent and fresh modes.
- devbox CLI calls are tested against recorded command and output fixtures, not real containers.
- **Acceptance**: the MVP workflow, run through the daemon and CLI against real devbox containers. This is opt-in or
  manual, because it needs containers and model credentials.

## Left to the builder

- Module layout, class and method names, and how the environment interface is split up (one class, or provider plus
  instance).
- The exact prompt template for entering a node, and how the start ref and child results are presented.
- How the registry of containers and sessions is stored, beyond surviving a daemon restart.
- Exact CLI command names and flags, and the HTTP route shapes.
- The devbox JSON output formats and the host-address mechanism (within the devbox repo's conventions).
- Whether `messages.py` survives at all.

# devbox Coordinator Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Give devbox the machine-readable, non-interactive surface the smagentic coordinator needs: `--json` output,
`land --onto` with abort-on-conflict, a host address for guests, ACP model and effort for Pi, and devbox instructions in
Claude ACP sessions.

**Architecture:** Small additions to devbox's existing CLI → `App` → `Engine`/`Repository` layers, following
`devbox/AGENTS.md`: `App` owns behaviour and the CLI stays thin; decisions are pure functions tested on plain data; the
engine is faked in App tests; JS launcher code is tested with `node --test` against a fake Pi SDK.

**Tech Stack:** Python 3.12+ (devbox), argparse, Apple `container` / rootless Podman, Node 24 (Pi launcher, Claude
wrapper), `@agentclientprotocol/sdk@2.6.0`.

**Spec:** `docs/superpowers/specs/2026-11-28-smagentic-rewrite-design.md` (section "devbox changes (in scope)").

**Repo:** `/Users/adam/code/devbox`. Work in a worktree on a branch, as `AGENTS.md` requires:
`git worktree add .worktrees/coordinator -b coordinator && cd .worktrees/coordinator && uv sync --locked`.
Stop for approval before landing.

## Global Constraints

- Follow `/Users/adam/code/devbox/AGENTS.md` (worktree, `uv run pytest` after every change, `uv run prek run --all-files` before asking to land, `git merge --ff-only` to land).
- `--json` output goes to stdout as a single JSON document; every human-readable line those commands print today goes to stderr when `--json` is set.
- Without `--json`, existing output and behaviour are unchanged (the existing tests must keep passing untouched, except where a test pins the parser's defaults table).
- Never put secret values in argv, saved state, or JSON output.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## JSON contract (consumed by smagentic's devbox environment)

```jsonc
// devbox new <harness> --no-launch --json
{"id": "devbox-teal", "workdir": "/workspace/proj", "harness": "pi", "branch": "main", "base": "<sha>"}
// devbox fetch <id> --json   (one entry per branch in the clone)
[{"ref": "refs/devbox/devbox-teal/feature", "commit": "<sha>", "commits": 2, "rewritten": false,
  "watched": [], "branch": "teal/feature", "branch_current": true}]
// devbox land <id> <branch> --no-sync --onto <target> --json
{"target": "main", "fetched": "<sha>", "rebased": "<sha>"}
// devbox host-address --json
{"address": "192.168.64.1"}
```

Failures keep today's behaviour: message on stderr as `devbox: …`, exit status 1, nothing on stdout.

## Review Focus

- `new --json` run without a TTY must not prompt or hang (for example on the Apple `container system start` prompt); it must fail with exit 1 and a message instead.
- `land --onto` where the named branch exists but isn't the checked-out one must refuse *before* any rebase starts, leaving the checkout untouched.
- A conflicting rebase in non-interactive `land` must leave the host checkout exactly as before (`git status` clean, no `.git/rebase-merge`), and the landed local branch must still exist so the user can retry.
- `fetch --json` for a branch with no commits beyond the host HEAD must still appear, with `"branch": null` and its `commit`, so callers can tell "unchanged" from "missing".
- Pi `session/set_config_option` with an unknown model value must return a JSON-RPC error naming the value, not silently keep the old model.

---

### Task 1: `--json` for `new`, `fetch` and `land`; `land --onto` with abort on conflict

**Files:**
- Modify: `src/devbox/cli.py` (`_new`, `_fetch`, `_land`), `src/devbox/repository.py` (`Fetched`, `landing_target`, `Git.land`), `src/devbox/app.py` (`App.new` return, `App.land`)
- Test: `tests/test_cli.py`, `tests/test_land.py`, `tests/test_fetch.py`

**Interfaces:**
- Produces: `Fetched.commit: str` (tip sha). `App.new(...) -> str` is unchanged. The CLI builds the `new` JSON from the saved metadata (`workdir`, `harness`, `branch`, `base`). `landing_target(checkout, fetched, onto: str | None = None) -> str`. `Repository.land(fetched, *, abort_on_conflict: bool = False) -> Landed`. `App.land(id, branch, confirm, *, onto: str | None = None, abort_on_conflict: bool = False) -> Landing`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_cli.py
def test_new_json_prints_only_the_instance_document(tmp_path, monkeypatch, capsys, project, harness):
    # App.new stubbed to print progress and return an id; metadata saved with workdir/harness/branch/base.
    ...
    out = capsys.readouterr()
    assert json.loads(out.out) == {"id": "devbox-aabb", "workdir": "/workspace/p", "harness": "pi", "branch": "main", "base": "abc"}
    assert "Created" in out.err  # progress diverted to stderr

def test_fetch_json_lists_every_branch_with_its_commit(...):
    assert json.loads(out.out)[0] == {"ref": "refs/devbox/devbox-aabb/feature", "commit": "c1", "commits": 0,
        "rewritten": False, "watched": [], "branch": None, "branch_current": False}

def test_land_json_and_onto_are_passed_through(...):
    land.assert_called_once_with("devbox-aabb", selected, ANY, onto="main", abort_on_conflict=True)
    assert json.loads(out.out) == {"target": "main", "fetched": "f", "rebased": "r"}

# tests/test_land.py  (real repositories, per AGENTS.md)
def test_landing_target_refuses_a_different_checked_out_branch(): # onto="main" while HEAD is refs/heads/dev
    with pytest.raises(DevboxError, match="check out main"): landing_target(checkout, fetched, onto="main")

def test_conflicting_land_aborts_and_leaves_checkout_and_branch_intact(repository):
    with pytest.raises(DevboxError, match="conflict"):
        Git(repository).land(fetched, abort_on_conflict=True)
    assert git_output(repository, "status", "--porcelain") == ""
    assert not (repository / ".git/rebase-merge").exists()
    assert git_output(repository, "rev-parse", "--verify", f"refs/heads/{fetched.branch}") is not None
```

- [ ] **Step 2: Run them to see them fail** — `uv run pytest tests/test_cli.py tests/test_land.py tests/test_fetch.py -q` → FAIL (unknown `--json`/`--onto`, no `commit` field).
- [ ] **Step 3: Implement.**
  - `--json` on `new`, `fetch` and `land`: wrap the App call in `contextlib.redirect_stdout(sys.stderr)`, then print one `json.dumps` document.
  - `new --json` implies `--detach`, and its document comes from `app.store.metadata(id)`.
  - `Fetched.commit` comes from `Tip.new`.
  - `land` gains `--onto BRANCH`: `landing_target` refuses unless `checkout.head == f"refs/heads/{onto}"`, with the message `Cannot land in …: check out {onto} first`.
  - `abort_on_conflict` defaults to `not (stdin and stdout are TTYs)` in the CLI. `Git.land` then runs `git rebase --abort` after a failed rebase and raises `DevboxError("Cannot land: rebase conflict; the checkout was restored")`.
  - Interactive behaviour is unchanged.
- [ ] **Step 4: Run** `uv run pytest -q` → all pass.
- [ ] **Step 5: Document** the three flags in `README.md` (usage block and "Fetch, Review, and Land"), then commit: `Add --json output and land --onto for coordinators`.

### Task 2: `devbox host-address`

**Files:**
- Modify: `src/devbox/engine/engine.py` (`Engine.host_address`), `src/devbox/engine/apple.py`, `src/devbox/engine/podman.py`, `src/devbox/cli.py`, `tests/fakes.py`
- Test: `tests/engine/test_apple.py`, `tests/engine/test_podman.py`, `tests/test_cli.py`

**Interfaces:**
- Produces: `Engine.host_address() -> str`, the address a guest uses to reach a listener on the host, which is also the host address to bind it to. `devbox host-address [--json]` prints the bare address, or `{"address": …}` with `--json`.

- [ ] **Step 1: Write the failing tests.**
  - Apple: given `container network ls --format json` output with subnet `192.168.64.0/24`, `host_address()` returns `"192.168.64.1"` (the subnet's first host).
  - Podman: `host_address()` raises `DevboxError` matching `"not supported"`.
  - CLI: `["host-address", "--json"]` prints `{"address": "192.168.64.1"}` from a `FakeEngine` whose `host_address` returns that.
- [ ] **Step 2: Run them to see them fail** → FAIL.
- [ ] **Step 3: Implement.** Apple parses the default network's subnet with `ipaddress.ip_network(...)` and returns `str(next(net.hosts()))`. Podman raises `DevboxError("host-address is not supported on Podman yet")`.
- [ ] **Step 4: Run** `uv run pytest -q` → all pass.
- [ ] **Step 5: Document** it in README "Coordinated instances" (guests reach that address, and any other container on the bridge can too, so listeners must authenticate). Commit: `Add devbox host-address`.

### Task 3: Model and effort as ACP config options in `devbox-pi --acp`

**Files:**
- Modify: `src/devbox/assets/harnesses/pi/launcher.mjs` (`PiAcpAgent`, `serveAcp`), `src/devbox/assets/harnesses/pi/README.md` (ACP section)
- Test: `tests/pi/acp.test.mjs`

**Interfaces:**
- Produces: `PiAcpAgent.configOptions(state) -> SessionConfigOption[]`, returned by `newSession` as `configOptions` and by `setConfigOption`:
  - `{id: "model", name: "Model", category: "model", type: "select", currentValue: "<provider>/<id>", options: [{value: "<provider>/<id>", name: "<model name>"}]}`, built from `session.modelRuntime.getAvailableSnapshot()` and `session.model`.
  - `{id: "thought_level", name: "Thinking", category: "thought_level", type: "select", currentValue: session.thinkingLevel, options: session.getAvailableThinkingLevels().map(l => ({value: l, name: l}))}`.

  `PiAcpAgent.setConfigOption({sessionId, configId, value}) -> {configOptions}` uses `session.setModel(model)` and `session.setThinkingLevel(level)`. `serveAcp` registers `"session/set_config_option"`.

- [ ] **Step 1: Write the failing tests** (in `acp.test.mjs`, extending `FakeSession` with `model`, `thinkingLevel`, `modelRuntime.getAvailableSnapshot()`, `getAvailableThinkingLevels()`, `setModel` and `setThinkingLevel`):
  - `newSession` returns both options with the current values.
  - `setConfigOption` with `"openai/gpt-6.2-sol"` calls `setModel` with that model object and returns the updated `currentValue`.
  - An unknown model rejects with `/Unknown model: nope\/x; available: openai\/gpt-6.2-sol/`.
  - An unknown thinking level rejects, listing the levels.
  - The `serveAcp` wiring test now lists `"session/set_config_option"`.
- [ ] **Step 2: Run** `node --test tests/pi/acp.test.mjs` → FAIL.
- [ ] **Step 3: Implement** as specified in Interfaces.
- [ ] **Step 4: Run** `node --test tests/pi/acp.test.mjs` and `uv run pytest -q` → pass.
- [ ] **Step 5: Update** the Pi README ACP section ("model and thinking level are ACP session config options") and remove "model or mode selection" from its "Not supported" line. Commit: `Expose Pi model and thinking level as ACP config options`.

### Task 4: Devbox instructions in Claude ACP sessions

**Files:**
- Create: `src/devbox/assets/harnesses/claude/acp-wrapper.mjs`
- Modify: `src/devbox/assets/harnesses/claude/Containerfile` (COPY the wrapper as `/usr/local/bin/devbox-claude-acp`), `src/devbox/assets/harnesses/claude/profile.toml` (`acp_command`), `README.md` (Coordinated instances)
- Test: `tests/claude/acp-wrapper.test.mjs`, `tests/test_coordinated.py` (profile assertion), `tests/test_claude.py` (wrapper test runner, as `tests/test_pi_launcher.py` does)

**Interfaces:**
- Produces: `acp_command = ["devbox-claude-acp", "--append-system-prompt", "/home/agent/.devbox/environment.md"]`. The wrapper spawns `claude-agent-acp` and relays newline-delimited JSON both ways unchanged, except for client→agent requests with method `session/new`, `session/load` or `session/resume`. For those it sets `params.systemPrompt = {append: <file text>}` when `params.systemPrompt` is absent, and appends with a blank line when `params.systemPrompt.append` exists. It exports `injectSystemPrompt(message, text) -> message` for tests. The child's exit status becomes the wrapper's.

- [ ] **Step 1: Write the failing tests:**
  - `injectSystemPrompt` adds `systemPrompt.append` to `session/new`, merges with an existing `append`, and leaves `session/prompt` and notifications byte-identical.
  - A relay test spawns the wrapper with a fake child (a Node script echoing lines with a marker) and checks the round trip and the exit status.
  - `test_coordinated.py`: the Claude profile's `acp_command[0] == "devbox-claude-acp"`.
- [ ] **Step 2: Run** `node --test tests/claude/acp-wrapper.test.mjs` and `uv run pytest tests/test_coordinated.py -q` → FAIL.
- [ ] **Step 3: Implement** the wrapper with `node:child_process.spawn` and `node:readline` line splitting. It must not buffer whole streams, and must forward the child's stderr unchanged.
- [ ] **Step 4: Run** `uv run pytest -q` → pass.
- [ ] **Step 5: Verify by hand:**
  1. `devbox new claude --no-launch --project <small repo>`.
  2. Pipe `initialize` and `session/new` into `devbox acp <id>`. The responses parse, and stdout carries only protocol.
  3. Ask "what is your devbox instance id?" through the smagentic scratch experiment script (or any ACP client); the answer names the instance from `environment.md`.
  4. `devbox rm` the instance.

  Commit: `Append devbox instructions to Claude ACP sessions`.

### Task 5: Land

- [ ] Run `uv run prek run --all-files` and `uv run pytest`, then ask the user for approval. After approval, rebase onto `main` and `git merge --ff-only coordinator` from the primary checkout, then remove the worktree and branch.

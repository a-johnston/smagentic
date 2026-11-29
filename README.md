# smagentic

A coordinator for workflows of containerized coding agents.

A workflow is a state machine. Its agent nodes are sessions of coding harnesses (Claude Code, Pi) running in
[devbox](../devbox) containers, driven over the [Agent Client Protocol](https://agentclientprotocol.com/). Nodes hand
work to each other as VCS branches: an agent commits on a branch and calls `transition`. smagentic then checks that the
working tree is clean and the branch exists, and delivers it straight into the next node's container. The host checkout
only changes when work is landed. Agents can spawn child workflows, which run in their own containers and hand their
branches back to the parent; they don't land. Agents cannot change their own workflow.

Other node types are user states, which pause until someone replies, method states (Python callables, such as landing
the work onto the host branch) and terminal states.

## Quickstart

You need [devbox](../devbox) on `PATH`, with its `pi` and `claude` harnesses logged in.

```bash
uv sync
PROJECT=~/code/myproject uv run smagentic host examples/implement_review_approve.yaml --db-path tasks.db
```

In another terminal:

```bash
uv run smagentic run implement_review_approve "Add a hello() function to hello.py" --follow
# ...the implementer (Pi) works, the reviewer (Claude) reviews; the task waits at "approve"
uv run smagentic nodes TASK_ID                 # the task's containers, to `devbox attach` or `devbox review`
uv run smagentic reply TASK_ID --transition land
```

Landing rebases the reviewed branch onto the branch the host checkout had when the task started and fast-forwards it.
The host checkout must still be on that branch, and clean, when you reply `land`. If it isn't, the task goes back to
`approve` with the error.

## Configuration

A config names its agents (harness, model, effort), its environments (where agents run, and the host project), and its
workflows. See [examples/implement_review_approve.yaml](examples/implement_review_approve.yaml).

```yaml
agents:
  reviewer: {harness: claude, model: opus, effort: high}

environments:
  devbox:work:
    project: ${PROJECT}    # ~ and environment variables are expanded

workflows:
  state_machine:review_only:
    initial_state: review
    states:
      agent:review:
        agent: reviewer
        environment: work
        transitions: [done]
        prompt: Review the branch you start from.
      terminal:done: {}
```

- `model` and `effort` are matched against the harness's ACP session config options (categories `model` and
  `thought_level`), by value id or display name. A value the harness doesn't offer fails the step, and the error lists
  the values it does offer.
- Agent states with the same `role` (by default, the state name) share a container and conversation within a task. Set
  `fresh: true` to start each entry anew.
- `timeout: SECONDS` on an agent state fails the step if the agent hasn't transitioned by then (no limit by default).
- An agent hands work on with `transition(branch=…)`, which must name a local branch with its work committed, or the
  unchanged branch it started from.
- A step after `spawn_workflow` calls, a user state included, waits for all the children and gets their results and
  branches.
- Agents run without permission prompts. The container is the boundary.
- Configs can `include` other files and import `modules` (for custom state or environment types).

## CLI

```bash
smagentic host CONFIG... [--host H] [--port P] [--db-path tasks.db] [--workers N]
smagentic run WORKFLOW MESSAGE [--context KEY=VALUE] [--follow]
smagentic tasks
smagentic task TASK_ID
smagentic reply TASK_ID [MESSAGE] [--transition STATE]   # interactive without a message
smagentic cancel TASK_ID                                 # stop a running or waiting task
smagentic nodes TASK_ID
smagentic release TASK_ID                                # remove a stopped task's containers
smagentic workflows
smagentic workflow NAME
```

Client commands take `--url`, or use `$SMAGENTIC_URL`, or `http://localhost:8000`. The daemon has no authentication;
bind it to localhost. (If agents in containers could reach it, they could answer their own user gates.)

`--workers` is how many steps run at once, across tasks and spawned children (default 1: one at a time).

The daemon keeps containers across restarts (with `--db-path`), so a task picks up where it was. Sessions start a new
conversation in the same container. A task's containers are removed once it finishes successfully. A task that fails
or is cancelled keeps them, so you can look inside (`smagentic nodes`) or resubmit it from a good step. They go when a
rerun succeeds, or with `smagentic release`. If a container has gone or stopped (for example after a reboot), the node
gets a new one set up from its start branch, and its prompt says so. Anything it hadn't handed off is lost.

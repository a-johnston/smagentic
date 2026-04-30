# smagentic

Work-in-progress framework for running structured agentic workflows. Currently, one workflow pattern is implemented for
structuring tasks as state machines with agent-driven transitions. Agents are configured to operate within the scope of
individual states and call a special `transition` tool to signal to the workflow runner when and where to transition.
The workflow implementation is responsible for tracking the chain of execution and translates internal state to a common
action type which can be used by the runner and storage implementations to distribute, track, and serialize work units.

This differs from many other agent-driven work models as agents have control over their local execution and can spawn
arbitrary sub-workflows, but cannot modify or drive their own workflow outside of the tools that workflow gives them, eg
an agent can call the `transition` tool but cannot modify the structure of its state machine. The state machine can be
configured with a variety of node types including method calling nodes and user-input nodes. This allows for async user
interactivity, for example to clarify a point for an agent, or for specific method handlers to be called without relying
on an agent to consistently call the right tool at the right time. An example of when this could be practical is for
setting up independent worktrees for agents and correctly handling various edge cases when landing agent changes back to
mainline, without the agent needing to directly handle the appropriate rebase commands etc. As the workflow itself is
agnostic to agents, each element of the workflow can be configured with the most appropriate agent available, including
things like picking appropriate toolsets or models for the nature of the task at hand. A cheap local model can be used
in one place, and a more sophisticated cloud hosted model can be used in another.

Currently, the native agent can be configured to use either Ollama or Anthropic as a provider, or an arbitrary agent
can be used via ACP. In the case of ACP agents, the native smagentic tools are exposed to that agent by hosting an MCP
server for the ACP server to call against.

## Installation

Several options are available to manage dependencies and features:

- `smagentic`: Core types and CLI only
- `smagentic[anthropic]`: Anthropic provider
  - Reads `ANTHROPIC_API_KEY` from the environment
- `smagentic[ollama]`: Ollama provider
  - Accepts a `host` field which defaults to `localhost:11434`
- `smagentic[mcp]`: MCP toolbox support
- `smagentic[lsp]`: LSP toolbox support
- `smagentic[acp]`: ACP agent support
- `smagentic[server]`: HTTP server
- `smagentic[all]`: Everything

## Configuration and Running

Smagentic is designed to be run as a long-running process, either as a local daemon or a remote server, via
`smagentic host` and then interacted with through a CLI to submit new workflow runs, resolve permission and user input
requests, query status, etc. The host process is provided with one or more config files which define the available
workflows. The user CLI is expected to have the core smagentic library available but not necessarily the same set of
workflows or extension modules. The host process and internal architecture currently does not have any handling for
authentication or per-user namespacing. By default the host process uses an in-memory task store but sqlite can be
used for persistent state by providing `--db-path`:

```bash
smagentic host config.yaml --db-path tasks.db
```

Config files can be YAML, TOML, or JSON dictionaries and can include other files with a top-level `include`:

```yaml
# workflow.yaml
include:
  - common.yaml

workflows:
  state_machine:code_review:
    description: "..."
    initial_state: implement

    states:
      agent:implement:
        agent: my_agent
        transitions: [review, done]
        prompt: "..."

      agent:review:
        agent: my_agent
        transitions: [implement, done]
        prompt: "..."

      terminal:done: {}
```

```yaml
# common.yaml
agents:
  my_agent:
    provider:
      type: anthropic
      model: claude-opus-4-6
    system_prompt: "..."
    toolboxes: [files]

toolboxes:
  files:
    type: file_access
    description: Read and write project files.
    default_open: true
```

## CLI

Once a host is running, the CLI is used to interact with it:

```bash
# Run a workflow with optional starting context
smagentic run WORKFLOW MESSAGE [--context KEY=VALUE]

# Show current task information
smagentic tasks
smagentic task TASK_ID

# Show workflow information
smagentic workflows
smagentic workflow WORKFLOW_NAME

# Unblock pending states. Interactive if either MESSAGE or --transition are omitted.
smagentic reply TASK_ID MESSAGE --transition OPTION

# List pending permission requests
smagentic permissions

# Approve/deny permission requests
smagentic permit TOOL_CALL_ID allow
smagentic permit TOOL_CALL_ID deny
smagentic permit TOOL_CALL_ID allow --persist
```

All client commands accept a `--url` argument, or otherwise default to `SMAGENTIC_URL` or `localhost:8000`.

## StateMachineWorkflow

`StateMachineWorkflow` is the one workflow implementation currently provided. It is a concrete implementation of the
abstract `Workflow` interface and is not a structural requirement of the framework. The built-in state types are:

- `State`: Abstract base model
  - `prompt`: Message associated with the state
  - `file_access`: Read/write access to the workflow scratch directory, if provided
- `AgentState`: Runs an agent loop until the agent calls `transition` with a valid state name
  - `agent`: Which agent to use for this state
  - `transitions`: List of possible states this state can transition to
  - `permissions`: Permissions for tool calls
  - `role`: Optional role name to use instead of the state name when resuming a session
- `UserState`: Pauses the workflow execution until the user provides the next transition
  - `transitions`: List of possible states for the user to select between
- `MethodState`: Calls a given method and passes the returned string or exception to the next state.
  - `fn`: Callable which accepts no arguments and returns a string
  - `to_state`: On-success transition
  - `error_state`: Optional on-exception transition. If an exception is raised and this is unset, the workflow terminates.
- `TerminalState`: Ends the workflow run

## Tools and Permissions

Smagentic organizes tools into toolboxes as a convenience for both configuration and runtime token management. Agents
can open and close individual toolboxes to keep the active tool list focused. Three toolbox types are provided:

- `file_access`: Basic file read/write tools with path-scoped permissions.
- `lsp`: Code navigation via `multilspy`. Exposes `find_definition`, `find_references`, `document_symbols`, `hover_info`,
  and `workspace_symbols`. Requires `smagentic[lsp]`.
- `mcp`: Connects to an external MCP server and wraps its tools as a toolbox. Supports stdio and HTTP transports:

```yaml
toolboxes:
  mcp:foobar:
    transport:
      type: stdio
      command: foobar
      args: [fizz, --buzz, /tmp]

  mcp:example:
    transport:
      type: http
      url: https://example.com/mcp
      headers:
        Authorization: token
```

Tools can be tagged with the permissions they require, or they can request permissions dynamically during execution.
Permission requests are queued for async user approval via `smagentic permissions` and `smagentic permit`. Approved and
denied decisions are tracked per workflow run and per agent role, and can be broadened into persistent matching rules
with `--persist`.

## Code-mode tool calling

Instead of calling individual tools in sequence, agents can call their available tools through python code using the
`make_code_tool` tool helper. Agent code runs in a sandboxed interpreter via `pydantic-monty` with access to the
agent's other non-exiting tools.

## ACP Agents

External agents can be configured via [Agent Communication Protocol](https://agentclientprotocol.com/) can be used in
place of the built-in agent. Currently ACP only supports stdio transport:

```yaml
agents:
  acp:claude:
    transport:
      type: stdio
      command: [node, /opt/homebrew/bin/claude-agent-acp]
```

Smagentic toolboxes are exposed to the ACP agent via an MCP server. Permission requests from the ACP agent surface
through the same permission flow as the native agent.

## TODO

- Wrap MCP tool calls with general permission requests
- Expand upon built-in toolbox capabilities

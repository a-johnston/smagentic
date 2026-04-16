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

Currently, the native agent can be configured to use either ollama or anthropic as a provider, or an arbitrary agent
can be used via ACP. In the case of ACP agents, the native smagentic tools are exposed to that agent by hosting an MCP
server for the ACP server to call against.


## Configuration and Running

Smagentic is designed to be run as a long-running process, either as a local daemon or a remote server, via `smagentic host ..`
and then interacted with through a CLI to submit new workflows runs, resolve permission and user input requests, query
status, etc. The host process is provided with one or more config files which define the available workflows. The user
CLI is expected to have the core smagentic library available but not necessarily the same set of workflows or extension
modules. The host process and internal architecture currently does not have any handling for authentication or per-user
namespacing.


## Tools and Permissions

Smagentic organizes tools into "toolboxes" as a convenience to both users configuring what tools are available to which
agents as well as for agents to choose which toolboxes are "opened" or "closed" to reduce token consumption when listing
available tools. Tools can either be tagged with permissions they require or dynamically request those permissions mid-
execution. Permissions are queued for async user approval. Users can optionally adjust a requested permission to create
a broader matching rule for future permission requests. Approved/denied permissions are tracked per workflow run and per
agent role. Currently, three toolboxes are provided: one for basic file access, one for basic LSP queries (via multilspy),
and one for external MCP servers. Note that at the moment MCP tool calls do not interact with the native permission
framework but this will be changed by adding a general permission request to the generated tool wrappers.


## Data Model

Like many other python projects, this codebase makes extensive use of pydantic. It introduces an extension to pydantic
`MagicModel` which allows for model classes to delegate to subclasses at validation time, similar to pydantic's support
for distriminated unions. Since type discrimination is against subclasses rather than a defined union, 3rd party code
can freely extend most parts of the smagentic codebase without needing to hook or touch internal logic or data models
while still retaining the benefits of polymorphic data models. A further extension to this is provided in the form of
`NamedMagicModel` which allows for model instances to be named and referred to by name within the same model validation
context. In practice, this allows config files used by the smagentic host to define top-level agents etc and reuse those
agents in multiple places throughout the same config file. Named instances are scoped to their parent validation frame.
An additional convenience is added for validating `dict[str, NamedMagicModel]` fields where the dictionary key can be
used to optionally inject the type discriminator key and instance name.

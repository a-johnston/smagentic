# smagentic

LLM agents composed into state machine workflows. Define states, assign an agent to each, and let them hand off work to one another via structured transitions — no direct agent-to-agent communication, no shared mutable state.

## Concepts

| Concept | Description |
|---|---|
| **Workflow** | A named directed graph of states with a designated initial state |
| **State** | A node in the graph. Has an agent config and a list of valid next states. Terminal states have no agent — they just collect the final output. |
| **Agent** | An LLM (any provider, any model) with a system prompt and optional tools |
| **Transition** | How agents signal completion. Every agent gets a `transition` tool injected automatically. Calling it hands the message off to the next state. |
| **Runner** | An async worker pool that pulls state tasks from a queue and executes them |

Agents never talk to each other directly. They receive a message, do work (potentially calling tools across multiple turns), and then call `transition(to_state=..., message=...)` to hand off to the next state. The queue is the only shared structure.

## Installation

Requires Python 3.11+. Uses [uv](https://github.com/astral-sh/uv) for environment management.

```bash
git clone ...
cd smagentic2
uv venv && uv pip install -e .
```

Set your Anthropic API key if using Anthropic models:

```bash
export ANTHROPIC_API_KEY=sk-...
```

## Quickstart

### Define a workflow in Python

```python
import asyncio
import smagentic
from smagentic import AgentConfig, AnthropicProvider, Runner, State, Workflow

provider = AnthropicProvider()

workflow = Workflow(
    name="code_review",
    initial_state="implement",
    states={
        "implement": State(
            transitions=["review", "done"],
            agent=AgentConfig(
                provider=provider,
                model="claude-opus-4-6",
                system_prompt="""You are a software engineer. Implement the requested feature.
When done, call transition(to_state="review", message=<your code>).
If you get feedback, revise and transition to review again.""",
            ),
        ),
        "review": State(
            transitions=["implement", "done"],
            agent=AgentConfig(
                provider=provider,
                model="claude-haiku-4-5-20251001",
                system_prompt="""You are a code reviewer. Review the code.
If it passes, call transition(to_state="done", message=<approved code>).
If it needs changes, call transition(to_state="implement", message=<feedback>).""",
            ),
        ),
        "done": State(terminal=True),
    },
)

async def main():
    async with Runner([workflow]) as runner:
        result = await runner.run(workflow, "Write a function that checks if a number is prime")
    print(result.output)

asyncio.run(main())
```

### Define a workflow in YAML

```yaml
name: code_review
initial_state: implement

states:
  implement:
    transitions: [review, done]
    agent:
      provider: anthropic
      model: claude-opus-4-6
      system_prompt: |
        You are a software engineer. Implement the requested feature.
        When done, call transition(to_state="review", message=<your code>).

  review:
    transitions: [implement, done]
    agent:
      provider: anthropic
      model: claude-haiku-4-5-20251001
      system_prompt: |
        You are a code reviewer. If the code passes, call transition(to_state="done", ...).
        If it needs changes, call transition(to_state="implement", message=<feedback>).

  done:
    terminal: true
```

Run it from the CLI:

```bash
smagentic run examples/code_review.yaml --message "Write a function that checks if a number is prime"

# Or get prompted interactively
smagentic run examples/code_review.yaml

# Validate a config without running
smagentic validate examples/code_review.yaml
```

## Providers

### Anthropic

```python
from smagentic.providers import AnthropicProvider

provider = AnthropicProvider()                        # reads ANTHROPIC_API_KEY
provider = AnthropicProvider(api_key="sk-...")        # explicit key
```

In YAML:
```yaml
agent:
  provider: anthropic
  model: claude-opus-4-6
```

### Ollama (local models)

```python
from smagentic.providers import OllamaProvider

provider = OllamaProvider()                           # defaults to localhost:11434
provider = OllamaProvider(host="http://10.0.0.1:11434")
```

In YAML (default host is `http://localhost:11434`):
```yaml
agent:
  provider: ollama
  model: gemma3
```

To point at a remote Ollama instance:
```yaml
agent:
  provider: ollama
  model: gemma3
  provider_options:
    host: "http://10.0.0.1:11434"
```

## Adding tools to agents

Tools are plain Python callables (sync or async). Assign them to an agent's `tools` list:

```python
from smagentic import Tool

def read_file(args: dict) -> str:
    return open(args["path"]).read()

agent = AgentConfig(
    provider=provider,
    model="claude-opus-4-6",
    system_prompt="...",
    tools=[
        Tool(
            name="read_file",
            description="Read a file from disk",
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
            handler=read_file,
        )
    ],
)
```

In YAML, tools reference Python callables by dotted import path:

```yaml
agent:
  tools:
    - name: read_file
      description: Read a file from disk
      handler: mypackage.tools.read_file
      parameters:
        type: object
        properties:
          path: {type: string}
        required: [path]
```

## Shared context

Agents can pass structured data forward via `context_updates` in the transition tool. This merges into a `context` dict that travels with the task across all states:

```
transition(to_state="review", message="Here is my code", context_updates={"language": "python"})
```

The context is available in `TaskResult.context` when the task completes.

## Multiple workers

```python
from smagentic import Runner, RunnerConfig

async with Runner([workflow], config=RunnerConfig(num_workers=4)) as runner:
    futures = await asyncio.gather(
        runner.submit(workflow, "Task 1"),
        runner.submit(workflow, "Task 2"),
        runner.submit(workflow, "Task 3"),
    )
    results = await asyncio.gather(*futures)
```

## Observability

Step events are emitted on every state transition:

```python
async with Runner([workflow]) as runner:
    async def watch():
        async for event in runner.events():
            print(f"step {event.step}: {event.from_state} → {event.to_state}")

    asyncio.create_task(watch())
    result = await runner.run(workflow, "Do something")
```

## Development

```bash
uv run pytest          # run tests
uv run ruff check      # lint
uv run ty check        # type check
```

## Architecture

```
User message
     │
     ▼
 StateQueue  ◄────────────────────────────────────────┐
     │                                                 │
     ▼                                                 │
  Worker                                               │
     │                                                 │
     ▼                                                 │
 AgentRunner (per state invocation)                    │
  ┌─────────────────────────────────────┐              │
  │  loop:                              │              │
  │   LLM ──► tool calls? ──► execute  │              │
  │              │                      │              │
  │         transition? ────────────────┼──► enqueue  ─┘
  └─────────────────────────────────────┘
                 │
           terminal state?
                 │
                 ▼
            TaskResult
```

The queue is the seam between the current in-memory implementation and a future persistent backend (SQLite, Redis, etc.). Workers only know how to dequeue, run, and enqueue — they are stateless.

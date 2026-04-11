# Code Tool Design

A meta-tool that lets agents write Python code against their toolset, executed in a [Monty](https://github.com/pydantic/monty) sandbox.

## Problem

Agents currently interact with tools one-at-a-time through the LLM tool-calling loop. This makes it awkward to compose tool calls with loops, conditionals, or data transformations — each requires a full round-trip through the provider.

## Solution

A factory function `make_code_tool(tools: list[Tool]) -> Tool` that returns a single `run_code` tool. When the agent calls it with a Python script, the script executes in Monty with the agent's tools available as external functions. The agent gets composability and control flow; the host retains security and tool execution control.

## Module

`smagentic/code.py` — flat in the package, no new subpackages.

## Public API

```python
def make_code_tool(tools: list[Tool]) -> Tool
```

- **Input**: The agent's current tool list. Tools with `return_to_workflow=True` are filtered out.
- **Output**: A `Tool` named `run_code` with parameters `code: str` and `goal: str`.
- **`return_to_workflow`**: `False` — the code tool is a normal tool, the agent keeps its turn.

The caller is responsible for including the returned tool in whatever tool list is passed to the agent. No automatic injection.

## Tool Parameters

| Parameter | Type | Description |
|-----------|------|-------------|
| `code` | `str` | Python source to execute in the Monty sandbox |
| `goal` | `str` | Brief description of what the code aims to accomplish |

## Stub Generation

A function `generate_stubs(tools: list[Tool]) -> str` converts a list of `Tool` objects into Python type stub text for Monty's `type_check_stubs` parameter.

For each tool:
- Function name from `tool.name`
- Parameters from `tool.parameters` JSON Schema (`string` -> `str`, `integer` -> `int`, `number` -> `float`, `boolean` -> `bool`, `array` -> `list`, `object` -> `dict`; optional params get `| None = None`)
- Docstring from `tool.description`
- Return type is `str` (tool results are always stringified)
- All stubs are plain `def` (not async) — Monty's start/resume makes external calls look synchronous to the script

Example output:
```python
def read_file(path: str) -> str:
    """Read the contents of a file."""
    raise NotImplementedError()
```

Stubs are **not** included in the tool's description to the LLM — the agent already knows its tools from the provider's tool-calling schema. Stubs are for Monty's type checker only.

## Execution

The `run_code` handler is async and follows this flow:

1. **Build external functions**: For each non-exiting tool, wrap its handler into a callable that:
   - Accepts `*args, **kwargs`
   - Maps positional args to the tool's parameter names (from JSON Schema `properties` key order)
   - Calls the real handler (async or sync via `inspect.iscoroutinefunction`)
   - Returns the string result

2. **Create Monty instance**: `Monty(code, type_check=True, type_check_stubs=stubs)` — no `inputs` since the agent defines literals inline.

3. **Start/resume loop**:
   - `result = monty.start()`
   - While `result` is a `FunctionSnapshot`: look up tool by `result.function_name`, invoke handler, `result = result.resume(return_value=output)`
   - On `MontyComplete`: return output + any captured stdout

4. **Error handling**:
   - Monty type-check errors: return the error message to the agent (not an exception — let it retry)
   - Tool execution errors: capture the exception string and return it from the external function (so the Monty script can see the error)
   - Unknown function name in the resume loop: return an error string

5. **Return value**: A string combining stdout (if any) and the script's output value.

## Exiting Tools

Tools with `return_to_workflow=True` (e.g. `transition`, `spawn_workflow`) are excluded from the external functions and stubs. This avoids confusing behavior where an exiting call happens inside the sandbox — the semantics wouldn't propagate correctly through `CommonAgent` today.

## Integration

`make_code_tool` is a pure factory — no changes to `CommonAgent`, `AgentState`, or YAML config in this design. The natural call sites are `CommonAgent.call()` or `AgentState.execute()`, but wiring is a follow-up.

## Dependencies

Add `pydantic-monty` to `pyproject.toml`.

## Testing

Tests in `tests/test_code.py`:

- **Stub generation**: Verify `generate_stubs` produces correct stubs with proper types, docstrings, optional parameters
- **Simple execution**: Pure computation script (no external functions) returns expected output
- **Tool invocation**: Script calls external functions, real handlers execute via start/resume, correct results returned
- **Multiple tool calls**: Script calls several tools in sequence, threading data between them
- **Exiting tools filtered**: Tools with `return_to_workflow=True` excluded from external functions and stubs
- **Type check error**: Code with wrong arg types returns error string, not exception
- **Tool error handling**: When a tool handler raises, error surfaced as string inside Monty script
- **Unknown function**: Calling a function not in tool set returns error

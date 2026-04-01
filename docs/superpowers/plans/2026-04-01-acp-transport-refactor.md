# ACP Transport Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace `acp-sdk` with `agent-client-protocol`, introduce a `Session` dataclass for per-state-execution session tracking, and introduce an `AcpTransport` abstraction (`StdioAcpTransport` as the first impl) so `AcpAgent` delegates transport to a pluggable `MagicModel`.

**Architecture:** `Session` is a plain dataclass (`messages_sent_count`, `session_id`) created by `AgentState.execute()` and threaded through every `agent.call()` in the state loop. `AcpTransport(MagicModel, abstract=True)` owns process lifecycle and protocol communication; `StdioAcpTransport` uses `spawn_agent_process` from `agent-client-protocol`. `AcpAgent` holds a `transport: AcpTransport` field and uses `session.messages_sent_count` to slice only new messages on each call.

**Tech Stack:** Python 3.14, `agent-client-protocol` (imports as `acp`), `pydantic` v2, `pytest-asyncio` (auto mode).

**Spec:** `docs/superpowers/specs/2026-04-01-acp-transport-refactor-design.md`

---

## File Map

| File | Action | Purpose |
|------|--------|---------|
| `smagentic/session.py` | Create | `Session` dataclass |
| `smagentic/agents/agent.py` | Modify | Add `session` kwarg to `Agent.call()` and `CommonAgent.call()` |
| `smagentic/workflows/fsm/agent_state.py` | Modify | Create and thread `Session` in `execute()` |
| `smagentic/agents/transport.py` | Create | `AcpTransport` abstract base + `StdioAcpTransport` |
| `smagentic/agents/acp.py` | Rewrite | Use `transport: AcpTransport` + `session` |
| `smagentic/__init__.py` | Modify | Export `Session` |
| `pyproject.toml` | Modify | Add `agent-client-protocol`, remove `acp-sdk` |
| `tests/helpers.py` | Modify | Add `FakeTransport` test helper |
| `tests/test_acp_agent.py` | Rewrite | Tests for new `AcpAgent` and `StdioAcpTransport` |
| `tests/test_agent.py` | Modify | Verify `session` kwarg is accepted and ignored |
| `tests/test_fsm.py` | No change | Session threading is transparent to FSM tests |

---

## Task 1: Session dataclass

**Files:**
- Create: `smagentic/session.py`
- Create: `tests/test_session.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_session.py
from smagentic.session import Session


def test_session_defaults():
    s = Session()
    assert s.messages_sent_count == 0
    assert s.session_id is None


def test_session_mutable():
    s = Session()
    s.messages_sent_count = 3
    s.session_id = "abc"
    assert s.messages_sent_count == 3
    assert s.session_id == "abc"


def test_session_explicit_construction():
    s = Session(messages_sent_count=5, session_id="xyz")
    assert s.messages_sent_count == 5
    assert s.session_id == "xyz"
```

- [ ] **Step 2: Run tests to confirm they fail**

```
uv run pytest tests/test_session.py -v
```

Expected: `ModuleNotFoundError: No module named 'smagentic.session'`

- [ ] **Step 3: Implement Session**

```python
# smagentic/session.py
from dataclasses import dataclass

__all__ = ["Session"]


@dataclass
class Session:
    messages_sent_count: int = 0
    session_id: str | None = None
```

- [ ] **Step 4: Run tests to confirm they pass**

```
uv run pytest tests/test_session.py -v
```

Expected: 3 passed.

- [ ] **Step 5: Lint and type-check**

```
uv run ruff check . --fix && uv run ruff format . && uv run ty check .
```

- [ ] **Step 6: Commit**

```
git add smagentic/session.py tests/test_session.py
git commit -m "feat: add Session dataclass"
```

---

## Task 2: Add `session` kwarg to `Agent.call()` and `CommonAgent.call()`

**Files:**
- Modify: `smagentic/agents/agent.py`
- Modify: `tests/test_agent.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_agent.py`:

```python
from smagentic.session import Session


async def test_agent_call_accepts_session_kwarg():
    """CommonAgent ignores session but must accept it without error."""
    response = AssistantMessage(content=[TextContent(text="Hello")])
    provider = MockProvider(responses=[response])
    agent = CommonAgent(name="agent", provider=provider)
    session = Session()
    result, _ = await agent.call([UserMessage(message="Hi")], session=session)
    assert response == result


async def test_agent_call_session_none_is_default():
    """Passing session=None is equivalent to omitting it."""
    response = AssistantMessage(content=[TextContent(text="Hello")])
    provider = MockProvider(responses=[response])
    agent = CommonAgent(name="agent", provider=provider)
    result, _ = await agent.call([UserMessage(message="Hi")], session=None)
    assert response == result
```

- [ ] **Step 2: Run tests to confirm they fail**

```
uv run pytest tests/test_agent.py::test_agent_call_accepts_session_kwarg tests/test_agent.py::test_agent_call_session_none_is_default -v
```

Expected: `TypeError: CommonAgent.call() got an unexpected keyword argument 'session'`

- [ ] **Step 3: Update Agent.call() abstract signature**

In `smagentic/agents/agent.py`, update the `Agent` abstract base and `CommonAgent`:

```python
# smagentic/agents/agent.py
import asyncio
import inspect
import logging
from abc import abstractmethod

from pydantic import Field

from smagentic.magic import NamedMagicModel
from smagentic.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    ToolResult,
)
from smagentic.providers import Provider
from smagentic.session import Session
from smagentic.tool import Tool
from smagentic.toolbox import Toolbox, make_toolbox_tools
from smagentic.util import partition

log = logging.getLogger(__name__)


class Agent(NamedMagicModel, abstract=True, default="common"):
    system_prompt: str = Field(default="")
    role: str = Field(default="")

    @abstractmethod
    async def call(
        self, messages: list[Message], *extra_tools: Tool, session: Session | None = None
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        raise NotImplementedError


class CommonAgent(Agent):
    provider: Provider
    tools: list[Tool] = Field(default_factory=list)
    toolboxes: list[Toolbox] = Field(default_factory=list)

    _tool_map: dict[str, Tool] | None = None

    async def get_all_tools(self, open_set: set[str], *extra_tools: Tool) -> list[Tool]:
        return [
            *self.tools,
            *extra_tools,
            *[t for tb in self.toolboxes if tb.name in open_set for t in await tb.get_tools()],
            *make_toolbox_tools(self.toolboxes, open_set),
        ]

    async def call(
        self, messages: list[Message], *extra_tools: Tool, session: Session | None = None
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        """Run the agent and return its message along with any tool calls which returns to the
        executing workflow. Normal tools are evaluated and the agent cycle runs until it either
        does not call tools or calls an exiting tool. The toolbox open set is initialised from
        default_open flags and resets on each call() invocation."""
        open_set: set[str] = {tb.name for tb in self.toolboxes if tb.default_open}

        while True:
            all_tools = await self.get_all_tools(open_set, *extra_tools)
            tool_map = {tool.name: tool for tool in all_tools}
            response = await self.provider.get_message(
                system=self.system_prompt,
                messages=messages,
                tools=all_tools,
            )
            messages.append(response)
            tool_calls = response.get_content(ToolCall)

            if tool_calls:
                results = await self._execute_tools(tool_calls, tool_map)
                exiting, normal = partition(results, ToolResult.returns_to_worfklow)
                if results:
                    messages.append(ToolMessage(tool_results=normal))
                if exiting:
                    return response, exiting
            else:
                return response, []

    async def _execute_tools(
        self, calls: list[ToolCall], tool_map: dict[str, Tool]
    ) -> list[ToolResult]:
        task_futures: list[asyncio.Future[ToolResult]] = []
        async with asyncio.TaskGroup() as group:
            for call in calls:
                task_futures.append(group.create_task(self._execute_tool(call, tool_map)))
        return [task.result() for task in task_futures]

    async def _execute_tool(self, call: ToolCall, tool_map: dict[str, Tool]) -> ToolResult:
        tool = tool_map.get(call.name)
        if tool is None:
            return ToolResult(
                tool_call=call,
                result=f"Error: unknown tool '{call.name}'",
                is_error=True,
            )
        try:
            if inspect.iscoroutinefunction(tool.handler):
                output = await tool.handler(**call.kwargs)
            else:
                output = await asyncio.to_thread(tool.get_callable(), **call.kwargs)
            return ToolResult(
                tool_call=call, result=output, return_to_workflow=tool.return_to_workflow
            )
        except Exception as exc:
            log.exception("Tool '%s' raised", call.name)
            return ToolResult(
                tool_call=call,
                result=f"Error: {exc}",
                is_error=True,
            )
```

- [ ] **Step 4: Run all tests to confirm no regressions**

```
uv run pytest tests/test_agent.py -v
```

Expected: all pass, including the two new tests.

- [ ] **Step 5: Lint and type-check**

```
uv run ruff check . --fix && uv run ruff format . && uv run ty check .
```

- [ ] **Step 6: Commit**

```
git add smagentic/agents/agent.py tests/test_agent.py
git commit -m "feat: add session kwarg to Agent.call() and CommonAgent.call()"
```

---

## Task 3: Thread Session through AgentState.execute()

**Files:**
- Modify: `smagentic/workflows/fsm/agent_state.py`

- [ ] **Step 1: Verify existing FSM tests pass (baseline)**

```
uv run pytest tests/test_fsm.py -v
```

Expected: all pass.

- [ ] **Step 2: Update agent_state.py to create and thread Session**

```python
# smagentic/workflows/fsm/agent_state.py
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, ClassVar

from smagentic.agents import Agent
from smagentic.messages import Message, UserMessage
from smagentic.session import Session
from smagentic.task import FinalizedTaskStep, PendingTaskStep
from smagentic.tool import Tool
from smagentic.workflows.fsm.states import State


@dataclass
class TransitionCall:
    to_state: str
    message: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)


def make_transition_tool(available_states: list[str]) -> Tool:
    indexed = [(state, i) for i, state in enumerate(sorted(available_states), start=1)]
    PossibleStates = Enum("PossibleStates", indexed)

    @Tool.from_function
    def transition(
        to_state: PossibleStates, message: str, context_updates: dict[str, Any] | None = None
    ) -> TransitionCall:
        """Transition from the current workflow state to the provided to_state with a message. Optionally accepts a map of
        context updates. Agents must call this when they are finished with their work.

        Args:
            to_state: Name of the state to transition to.
            message: Message to pass along to the next state.
            context_updates: Optional map of context updates.
        Returns:
            A TransitionCall instance containing the validated transition parameters.
        Raises:
            ValueError: The value of to_state is not a legal transition state.
        """
        if to_state not in available_states:
            raise ValueError(
                f"Illegal to_state={to_state!r}, options are {sorted(available_states)}"
            )
        return TransitionCall(
            to_state=to_state, message=message, context_updates=context_updates or {}
        )

    transition.return_to_workflow = True
    return transition


class AgentState(State):
    """State that runs an agent loop until the transition tool is called."""

    MAX_HINTS: ClassVar[int] = 20

    agent: Agent
    state_prompt: str
    transitions: list[str]

    def get_transitions(self) -> list[str]:
        return self.transitions

    async def execute(self, task: PendingTaskStep) -> PendingTaskStep | FinalizedTaskStep:
        transition_tool = make_transition_tool(self.transitions)

        # TODO: Optionally fetch message history for the entire workflow run, maybe using a new "agent role"
        # attribute to distinguish from the agent itself. session.session_id is the hook point for
        # future (run_id, state_name) -> session caching.
        session = Session()
        messages: list[Message] = [UserMessage(message=task.previous.message)]

        hints = 0

        while True:
            response, transition_calls = await self.agent.call(
                messages, transition_tool, session=session
            )

            if not transition_calls:
                hints += 1
                messages.append(
                    UserMessage(
                        message="No transition: please use the transition tool when you are done processing."
                    )
                )
            elif len(transition_calls) > 1:
                hints += 1
                messages.append(
                    UserMessage(
                        message="Ambiguous transition: please call the transition tool at most once."
                    )
                )
            else:
                transition = transition_calls[0].result
                if not isinstance(transition, TransitionCall):
                    raise ValueError
                return task.finalize(
                    message=transition.message, context_updates=transition.context_updates
                ).next_task(transition.to_state)

            if hints > AgentState.MAX_HINTS:
                raise RuntimeError("AgentState did not exit correctly")
```

- [ ] **Step 3: Run FSM tests to confirm no regressions**

```
uv run pytest tests/test_fsm.py -v
```

Expected: all pass (session is threaded through but CommonAgent ignores it).

- [ ] **Step 4: Lint and type-check**

```
uv run ruff check . --fix && uv run ruff format . && uv run ty check .
```

- [ ] **Step 5: Commit**

```
git add smagentic/workflows/fsm/agent_state.py
git commit -m "feat: create and thread Session in AgentState.execute()"
```

---

## Task 4: Add `agent-client-protocol` and create `AcpTransport` + `StdioAcpTransport`

**Files:**
- Modify: `pyproject.toml` (add `agent-client-protocol`; keep `acp-sdk` until Task 5)
- Create: `smagentic/agents/transport.py`
- Modify: `tests/helpers.py` (add `FakeTransport`)
- Create: `tests/test_transport.py`

- [ ] **Step 1: Add `agent-client-protocol` to dependencies**

In `pyproject.toml`, add to `dependencies` (keep `acp-sdk` for now — it will be removed in Task 5):

```toml
dependencies = [
    "acp-sdk>=1.0.0",
    "agent-client-protocol>=0.9.0",
    "aiosqlite>=0.20.0",
    "anthropic>=0.40.0",
    "fastapi>=0.115.0",
    "niquests>=3.0.0",
    "ollama>=0.4.0",
    "pydantic>=2.0.0",
    "pyyaml>=6.0",
    "rich>=13.0.0",
    "uvicorn[standard]>=0.32.0",
]
```

- [ ] **Step 2: Sync dependencies**

```
uv sync
```

Expected: `agent-client-protocol` installed. Verify with:

```
uv run python -c "import acp; print('ok')"
```

Expected: `ok`

- [ ] **Step 3: Inspect SDK types for session_update**

```
uv run python -c "
import inspect
from acp.interfaces import Client
print(inspect.getsource(Client))
"
```

Read the output to confirm the `session_update` and `request_permission` signatures match what's used in the implementation below. If the parameter names differ, adjust Step 5 accordingly.

- [ ] **Step 4: Write failing tests**

```python
# tests/test_transport.py
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from smagentic.agents.transport import AcpTransport, StdioAcpTransport
from smagentic.session import Session


def _make_mock_conn(session_id: str = "test-session-id") -> MagicMock:
    conn = MagicMock()
    conn.initialize = AsyncMock()
    conn.new_session = AsyncMock(return_value=MagicMock(session_id=session_id))
    conn.prompt = AsyncMock()
    return conn


def _make_spawn_cm(conn: MagicMock) -> MagicMock:
    """Async context manager that yields (conn, mock_proc)."""
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=(conn, MagicMock()))
    cm.__aexit__ = AsyncMock(return_value=None)
    return cm


def test_stdio_transport_type_discriminator():
    t = StdioAcpTransport(command=["node", "agent.js"])
    assert t.model_dump()["type"] == "stdio"


async def test_stdio_run_initializes_on_first_call():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    conn.initialize.assert_awaited_once_with(protocol_version=1)


async def test_stdio_run_creates_session_on_first_call():
    conn = _make_mock_conn(session_id="sess-abc")
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    conn.new_session.assert_awaited_once()
    assert session.session_id == "sess-abc"


async def test_stdio_run_reuses_session_on_second_call():
    conn = _make_mock_conn(session_id="sess-abc")
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session(session_id="sess-abc")  # already initialized
        await transport.run("second call", session)

    conn.new_session.assert_not_awaited()


async def test_stdio_run_does_not_reinitialize_on_second_call():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("first", session)
        await transport.run("second", session)

    assert conn.initialize.await_count == 1
    assert cm.__aenter__.await_count == 1


async def test_stdio_run_sends_prompt():
    conn = _make_mock_conn(session_id="sess-1")
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("do the thing", session)

    conn.prompt.assert_awaited_once()
    call_kwargs = conn.prompt.call_args.kwargs
    assert call_kwargs["session_id"] == "sess-1"
    # prompt is a list containing a text_block
    assert len(call_kwargs["prompt"]) == 1


async def test_stdio_close_exits_context_manager():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)
        await transport.close()

    cm.__aexit__.assert_awaited_once_with(None, None, None)


async def test_stdio_close_is_safe_before_connect():
    transport = StdioAcpTransport(command=["node", "agent.js"])
    await transport.close()  # must not raise


async def test_stdio_request_permission_raises():
    conn = _make_mock_conn()
    cm = _make_spawn_cm(conn)

    with patch("smagentic.agents.transport.spawn_agent_process", return_value=cm):
        transport = StdioAcpTransport(command=["node", "agent.js"])
        session = Session()
        await transport.run("hello", session)

    with pytest.raises(NotImplementedError):
        await transport._collector.request_permission(
            options=None, session_id="s", tool_call=None
        )
```

- [ ] **Step 5: Run tests to confirm they fail**

```
uv run pytest tests/test_transport.py -v
```

Expected: `ModuleNotFoundError: No module named 'smagentic.agents.transport'`

- [ ] **Step 6: Implement `smagentic/agents/transport.py`**

```python
# smagentic/agents/transport.py
import os
from abc import abstractmethod
from typing import Any

from acp import spawn_agent_process, text_block
from acp.interfaces import Client
from pydantic import PrivateAttr

from smagentic.magic import MagicModel
from smagentic.session import Session

log = __import__("logging").getLogger(__name__)


class _ResponseCollector(Client):
    """ACP Client implementation that collects streamed response text from session_update."""

    def __init__(self) -> None:
        self._parts: list[str] = []

    def reset(self) -> None:
        self._parts.clear()

    def collected(self) -> str:
        return "\n".join(self._parts)

    async def session_update(self, session_id: str, update: Any, **kwargs: Any) -> None:
        # Extract text blocks from the update payload. ACP updates produced by
        # update_agent_message(text_block(...)) have a 'content' list of blocks
        # with a 'text' attribute. If the structure differs, this silently skips.
        try:
            for block in update.content:
                if hasattr(block, "text"):
                    self._parts.append(block.text)
        except (AttributeError, TypeError):
            pass

    async def request_permission(self, options: Any, session_id: str, tool_call: Any, **kwargs: Any) -> Any:
        # TODO: Route to a new PendingAction-style type that surfaces the permission request
        # to the workflow caller, analogous to how PendingAction surfaces user input prompts.
        # Both would share a "prompt + options" shape. This will also be relevant for
        # CommonAgent when tool permission requests are needed.
        raise NotImplementedError("ACP tool permission requests are not yet supported")


class AcpTransport(MagicModel, abstract=True):
    @abstractmethod
    async def run(self, input: str, session: Session) -> str:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class StdioAcpTransport(AcpTransport):
    command: list[str]

    _collector: _ResponseCollector = PrivateAttr(default_factory=_ResponseCollector)
    _conn: Any | None = PrivateAttr(default=None)
    _cm: Any | None = PrivateAttr(default=None)

    async def _ensure_connected(self) -> None:
        if self._conn is not None:
            return
        cm = spawn_agent_process(self._collector, *self.command)
        conn, _ = await cm.__aenter__()
        self._cm = cm
        self._conn = conn
        await conn.initialize(protocol_version=1)

    async def run(self, input: str, session: Session) -> str:
        await self._ensure_connected()
        assert self._conn is not None

        if session.session_id is None:
            new_session = await self._conn.new_session(cwd=os.getcwd(), mcp_servers=[])
            session.session_id = new_session.session_id

        self._collector.reset()
        await self._conn.prompt(
            session_id=session.session_id,
            prompt=[text_block(input)],
        )
        return self._collector.collected()

    async def close(self) -> None:
        if self._cm is not None:
            await self._cm.__aexit__(None, None, None)
            self._cm = None
            self._conn = None
```

- [ ] **Step 7: Add `FakeTransport` to `tests/helpers.py`**

Append to `tests/helpers.py`:

```python
from smagentic.agents.transport import AcpTransport
from smagentic.session import Session


class FakeTransport(AcpTransport, key="fake"):
    """In-memory AcpTransport for testing. Pre-load responses; each run() pops one."""

    responses: list[str] = Field(default_factory=list)
    _calls: list[tuple[str, Session]] = PrivateAttr(default_factory=list)
    _closed: bool = PrivateAttr(default=False)

    async def run(self, input: str, session: Session) -> str:
        self._calls.append((input, session))
        return self.responses.pop(0) if self.responses else ""

    async def close(self) -> None:
        self._closed = True
```

Ensure the imports at the top of `tests/helpers.py` include the new imports. The file after this change should look like:

```python
from pydantic import Field, PrivateAttr, ValidationError

from smagentic.agents.transport import AcpTransport
from smagentic.magic import MagicModel
from smagentic.messages import AssistantMessage, TextContent, ToolCall
from smagentic.providers import Provider
from smagentic.session import Session


def unpack_validation_error(exc: ValidationError) -> Exception:
    return exc.errors()[0]["ctx"]["error"]


class MockProvider(Provider):
    name: str = Field(default="mock_provider")
    model: str = Field(default="mock_model")
    responses: list[AssistantMessage] = Field(default_factory=list)
    tools_in_calls: list[list[str]] = Field(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def get_message(self, *, system, messages, tools) -> AssistantMessage:
        r = self.responses[self._index]
        self.tools_in_calls.append([t.name for t in tools])
        self._index += 1
        return r


def make_transition_response(to_state: str, msg: str, tool_id: str = "t1") -> AssistantMessage:
    kwargs = {"to_state": to_state, "message": msg}
    return AssistantMessage(
        content=[
            TextContent(text="done"),
            ToolCall(id=tool_id, name="transition", kwargs=kwargs),
        ],
    )


def assert_magic_roundtrip[T: MagicModel](cls: type[T], instance: T) -> None:
    dump = instance.model_dump()
    new_instance = cls.model_validate(dump)
    assert instance == new_instance


class FakeTransport(AcpTransport, key="fake"):
    """In-memory AcpTransport for testing. Pre-load responses; each run() pops one."""

    responses: list[str] = Field(default_factory=list)
    _calls: list[tuple[str, Session]] = PrivateAttr(default_factory=list)
    _closed: bool = PrivateAttr(default=False)

    async def run(self, input: str, session: Session) -> str:
        self._calls.append((input, session))
        return self.responses.pop(0) if self.responses else ""

    async def close(self) -> None:
        self._closed = True
```

- [ ] **Step 8: Run transport tests**

```
uv run pytest tests/test_transport.py -v
```

Expected: all pass.

- [ ] **Step 9: Run full test suite to confirm no regressions**

```
uv run pytest -v
```

Expected: all pass (existing tests unaffected; `acp-sdk` still present).

- [ ] **Step 10: Lint and type-check**

```
uv run ruff check . --fix && uv run ruff format . && uv run ty check .
```

- [ ] **Step 11: Commit**

```
git add pyproject.toml smagentic/agents/transport.py tests/helpers.py tests/test_transport.py
git commit -m "feat: add AcpTransport and StdioAcpTransport with agent-client-protocol"
```

---

## Task 5: Refactor `AcpAgent` and remove `acp-sdk`

The existing `acp.py` tests cover behaviour of the old HTTP-based agent. This task rewrites both the implementation and the test file.

**Files:**
- Rewrite: `smagentic/agents/acp.py`
- Rewrite: `tests/test_acp_agent.py`
- Modify: `pyproject.toml` (remove `acp-sdk`)

- [ ] **Step 1: Write new test file**

```python
# tests/test_acp_agent.py
import pytest
from pydantic import ValidationError

from smagentic.agents.acp import (
    AcpAgent,
    _build_tool_preamble,
    _format_messages,
    _parse_tool_call_line,
)
from smagentic.messages import (
    AssistantMessage,
    TextContent,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.session import Session
from smagentic.tool import Tool

from .helpers import FakeTransport


# --- Construction ---

def test_acp_agent_requires_name():
    with pytest.raises(ValidationError):
        AcpAgent(transport=FakeTransport())


def test_acp_agent_type_discriminator():
    agent = AcpAgent(name="a", transport=FakeTransport())
    assert agent.model_dump()["type"] == "acp"


# --- Message formatting helpers (unchanged behaviour) ---

def _make_transition_tool() -> Tool:
    def transition(state: str) -> str:
        """Transition the workflow to the named state.

        Args:
            state: The target state name.
        """
        return state

    return Tool.from_function(transition, return_to_workflow=True)


def test_format_messages_user_message():
    msgs = [UserMessage(message="Hello")]
    assert _format_messages(msgs) == "User: Hello"


def test_format_messages_with_prefix():
    msgs = [UserMessage(message="Hi")]
    result = _format_messages(msgs, prefix="SYSTEM")
    assert result == "SYSTEM\n\nUser: Hi"


def test_format_messages_assistant_message():
    msgs = [AssistantMessage(content=[TextContent(text="Sure")])]
    assert _format_messages(msgs) == "Assistant: Sure"


def test_format_messages_tool_message():
    call = ToolCall(id="t1", name="echo", kwargs={"text": "hi"})
    result = ToolResult(tool_call=call, result="hi")
    msgs = [ToolMessage(tool_results=[result])]
    assert _format_messages(msgs) == "Tool result (echo): hi"


def test_format_messages_skips_empty_assistant():
    msgs = [AssistantMessage()]
    assert _format_messages(msgs) == ""


def test_build_tool_preamble_empty():
    assert _build_tool_preamble([]) == ""


def test_build_tool_preamble_lists_tools():
    tool = _make_transition_tool()
    preamble = _build_tool_preamble([tool])
    assert "TOOL_CALL:" in preamble
    assert "transition" in preamble
    assert "state" in preamble


def test_parse_tool_call_no_match():
    assert _parse_tool_call_line("Just some text") is None


def test_parse_tool_call_empty():
    assert _parse_tool_call_line("") is None


def test_parse_tool_call_valid():
    result = _parse_tool_call_line('TOOL_CALL: transition({"state": "done"})')
    assert result == ("transition", {"state": "done"})


def test_parse_tool_call_with_surrounding_text():
    text = 'I think we should move on.\nTOOL_CALL: transition({"state": "review"})\nThat is all.'
    result = _parse_tool_call_line(text)
    assert result == ("transition", {"state": "review"})


def test_parse_tool_call_malformed_json():
    result = _parse_tool_call_line("TOOL_CALL: transition({bad json})")
    assert result is None


def test_parse_tool_call_nested_args():
    result = _parse_tool_call_line('TOOL_CALL: foo({"a": {"b": 1}})')
    assert result == ("foo", {"a": {"b": 1}})


# --- call() behaviour ---

async def test_call_no_tool_call_returns_message_and_empty_list():
    transport = FakeTransport(responses=["Hello, I am an ACP agent."])
    agent = AcpAgent(name="bot", transport=transport)
    messages = [UserMessage(message="Hi")]
    session = Session()

    response, results = await agent.call(messages, session=session)

    assert isinstance(response, AssistantMessage)
    assert results == []
    assert len(messages) == 2  # UserMessage + AssistantMessage appended
    assert session.messages_sent_count == 2


async def test_call_tool_call_returns_tool_result():
    transport = FakeTransport(responses=['Transitioning.\nTOOL_CALL: transition({"state": "done"})'])

    def transition(state: str) -> str:
        return state

    transition_tool = Tool.from_function(transition, return_to_workflow=True)

    agent = AcpAgent(name="bot", transport=transport)
    messages = [UserMessage(message="proceed")]
    session = Session()

    response, results = await agent.call(messages, transition_tool, session=session)

    assert len(results) == 1
    assert results[0].return_to_workflow is True
    assert results[0].tool_call.name == "transition"
    assert results[0].tool_call.kwargs == {"state": "done"}


async def test_call_unknown_tool_returns_error_result():
    transport = FakeTransport(responses=['TOOL_CALL: nonexistent({"x": 1})'])
    agent = AcpAgent(name="bot", transport=transport)
    messages = [UserMessage(message="go")]
    session = Session()

    response, results = await agent.call(messages, session=session)

    assert len(results) == 1
    assert results[0].is_error is True
    assert "nonexistent" in results[0].result


async def test_call_transport_error_returns_error_message():
    from unittest.mock import AsyncMock, patch

    transport = FakeTransport()
    agent = AcpAgent(name="bot", transport=transport)

    with patch.object(transport, "run", new=AsyncMock(side_effect=RuntimeError("kaboom"))):
        response, results = await agent.call([UserMessage(message="hi")], session=Session())

    assert results == []
    assert "ACP error" in next((c.text for c in response.get_content(TextContent)), "")


async def test_call_transport_error_does_not_increment_messages_sent():
    from unittest.mock import AsyncMock, patch

    transport = FakeTransport()
    agent = AcpAgent(name="bot", transport=transport)
    session = Session()

    with patch.object(transport, "run", new=AsyncMock(side_effect=RuntimeError("fail"))):
        await agent.call([UserMessage(message="hi")], session=session)

    assert session.messages_sent_count == 0  # not incremented on error


async def test_call_sends_only_new_messages_on_second_call():
    """Messages already sent are not re-sent; only new messages go to transport."""
    transport = FakeTransport(responses=["First response.", "Second response."])
    agent = AcpAgent(name="bot", transport=transport)
    session = Session()
    messages = [UserMessage(message="first")]

    await agent.call(messages, session=session)
    first_input, _ = transport._calls[0]
    assert "first" in first_input

    messages.append(UserMessage(message="second"))
    await agent.call(messages, session=session)
    second_input, _ = transport._calls[1]

    assert "second" in second_input
    assert "first" not in second_input


async def test_call_includes_tool_preamble_in_input():
    transport = FakeTransport(responses=["No tool needed."])

    def transition(state: str) -> str:
        """Transition workflow."""
        return state

    transition_tool = Tool.from_function(transition, return_to_workflow=True)

    agent = AcpAgent(name="bot", transport=transport)
    messages = [UserMessage(message="go")]
    await agent.call(messages, transition_tool, session=Session())

    call_input, _ = transport._calls[0]
    assert "TOOL_CALL:" in call_input
    assert "transition" in call_input


async def test_call_tool_execution_error_returns_error_result():
    transport = FakeTransport(responses=['TOOL_CALL: boom({"x": 1})'])

    def boom(x: int) -> str:
        raise ValueError("kaboom")

    boom_tool = Tool.from_function(boom, return_to_workflow=True)

    agent = AcpAgent(name="bot", transport=transport)
    response, results = await agent.call([UserMessage(message="go")], boom_tool, session=Session())

    assert len(results) == 1
    assert results[0].is_error is True
    assert "kaboom" in results[0].result


async def test_call_non_workflow_tool_continues_loop():
    """A tool without return_to_workflow causes a second transport.run() call."""
    transport = FakeTransport(responses=[
        'TOOL_CALL: lookup({"key": "foo"})',
        "The value is bar.",
    ])

    def lookup(key: str) -> str:
        return "bar"

    lookup_tool = Tool.from_function(lookup, return_to_workflow=False)

    agent = AcpAgent(name="bot", transport=transport)
    messages = [UserMessage(message="what is foo?")]

    response, results = await agent.call(messages, lookup_tool, session=Session())

    assert len(transport._calls) == 2
    assert results == []
    assert "bar" in next((c.text for c in response.get_content(TextContent)), "")
    second_input, _ = transport._calls[1]
    assert "Tool result (lookup)" in second_input


async def test_close_delegates_to_transport():
    transport = FakeTransport()
    agent = AcpAgent(name="bot", transport=transport)
    await agent.close()
    assert transport._closed is True


def test_acp_agent_exported_from_package():
    from smagentic import AcpAgent as _AcpAgent  # noqa: PLC0415

    assert _AcpAgent is AcpAgent
```

- [ ] **Step 2: Run new tests to confirm they fail**

```
uv run pytest tests/test_acp_agent.py -v
```

Expected: failures on construction and `call()` tests (wrong fields).

- [ ] **Step 3: Rewrite `smagentic/agents/acp.py`**

```python
# smagentic/agents/acp.py
import asyncio
import inspect
import json
from collections.abc import Sequence
from typing import Any

from pydantic import Field

from smagentic.agents.agent import Agent
from smagentic.agents.transport import AcpTransport
from smagentic.messages import (
    AssistantMessage,
    Message,
    TextContent,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.session import Session
from smagentic.tool import Tool

log = __import__("logging").getLogger(__name__)


def _format_messages(messages: Sequence[Message], prefix: str = "") -> str:
    parts: list[str] = []
    if prefix:
        parts.append(prefix)
    for msg in messages:
        if isinstance(msg, UserMessage):
            parts.append(f"User: {msg.message}")
        elif isinstance(msg, AssistantMessage):
            texts = [c.text for c in msg.get_content(TextContent)]
            if texts:
                parts.append(f"Assistant: {' '.join(texts)}")
        elif isinstance(msg, ToolMessage):
            for r in msg.tool_results:
                parts.append(f"Tool result ({r.tool_call.name}): {r.get_str_result()}")
    return "\n\n".join(p for p in parts if p)


def _build_tool_preamble(tools: Sequence[Tool]) -> str:
    if not tools:
        return ""
    lines = [
        "You have the following tools available. To invoke a tool, respond with exactly one line:",
        'TOOL_CALL: tool_name({"param": "value"})',
        "",
        "Tools:",
    ]
    for t in tools:
        params = ", ".join(
            f"{pname}: {prop.get('type', 'any')}"
            for pname, prop in t.parameters.get("properties", {}).items()
        )
        lines.append(f"- {t.name}({params}) — {t.description}")
    return "\n".join(lines)


def _parse_tool_call_line(text: str) -> tuple[str, dict[str, Any]] | None:
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith("TOOL_CALL:"):
            continue
        rest = line[len("TOOL_CALL:"):].strip()
        paren_pos = rest.find("(")
        if paren_pos == -1:
            continue
        name = rest[:paren_pos].strip()
        args_str = rest[paren_pos + 1:]
        if args_str.endswith(")"):
            args_str = args_str[:-1]
        try:
            kwargs = json.loads(args_str)
            if isinstance(kwargs, dict):
                return name, kwargs
        except json.JSONDecodeError, ValueError:
            pass
    return None


class AcpAgent(Agent):
    transport: AcpTransport

    async def close(self) -> None:
        await self.transport.close()

    async def call(
        self, messages: list[Message], *extra_tools: Tool, session: Session | None = None
    ) -> tuple[AssistantMessage, list[ToolResult]]:
        _session = session or Session()
        all_tools = list(extra_tools)
        tool_map = {t.name: t for t in all_tools}

        while True:
            prefix_parts = [p for p in [self.system_prompt, _build_tool_preamble(all_tools)] if p]
            prefix = "\n\n".join(prefix_parts)
            new_messages = messages[_session.messages_sent_count:]
            run_input = _format_messages(new_messages, prefix=prefix)

            try:
                response_text = await self.transport.run(run_input, _session)
            except Exception as exc:
                log.exception("ACP transport run failed")
                return AssistantMessage(content=[TextContent(text=f"ACP error: {exc}")]), []

            response = AssistantMessage(content=[TextContent(text=response_text)])
            messages.append(response)
            _session.messages_sent_count = len(messages)

            parsed = _parse_tool_call_line(response_text)
            if parsed is None:
                return response, []

            name, kwargs = parsed
            tool = tool_map.get(name)
            call_id = f"acp-{_session.messages_sent_count}"

            if tool is None:
                error_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=f"Error: unknown tool '{name}'",
                    is_error=True,
                )
                return response, [error_result]

            try:
                if inspect.iscoroutinefunction(tool.handler):
                    output = await tool.handler(**kwargs)
                else:
                    output = await asyncio.to_thread(tool.get_callable(), **kwargs)
                tool_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=output,
                    return_to_workflow=tool.return_to_workflow,
                )
            except Exception as exc:
                log.exception("Tool '%s' raised", name)
                tool_result = ToolResult(
                    tool_call=ToolCall(id=call_id, name=name, kwargs=kwargs),
                    result=f"Error: {exc}",
                    is_error=True,
                    return_to_workflow=tool.return_to_workflow,
                )

            if tool_result.return_to_workflow:
                return response, [tool_result]

            messages.append(ToolMessage(tool_results=[tool_result]))
            # _session.messages_sent_count not updated here — ToolMessage is sent on next iteration
```

- [ ] **Step 4: Remove `acp-sdk` from `pyproject.toml`**

```toml
dependencies = [
    "agent-client-protocol>=0.9.0",
    "aiosqlite>=0.20.0",
    "anthropic>=0.40.0",
    "fastapi>=0.115.0",
    "niquests>=3.0.0",
    "ollama>=0.4.0",
    "pydantic>=2.0.0",
    "pyyaml>=6.0",
    "rich>=13.0.0",
    "uvicorn[standard]>=0.32.0",
]
```

- [ ] **Step 5: Sync dependencies**

```
uv sync
```

- [ ] **Step 6: Run the new ACP agent tests**

```
uv run pytest tests/test_acp_agent.py -v
```

Expected: all pass.

- [ ] **Step 7: Run the full test suite**

```
uv run pytest -v
```

Expected: all pass.

- [ ] **Step 8: Lint and type-check**

```
uv run ruff check . --fix && uv run ruff format . && uv run ty check .
```

- [ ] **Step 9: Commit**

```
git add pyproject.toml smagentic/agents/acp.py tests/test_acp_agent.py
git commit -m "feat: refactor AcpAgent to use AcpTransport and Session; replace acp-sdk with agent-client-protocol"
```

---

## Task 6: Export `Session` from the top-level package

**Files:**
- Modify: `smagentic/__init__.py`

- [ ] **Step 1: Write failing test**

Add to `tests/test_session.py`:

```python
def test_session_exported_from_package():
    from smagentic import Session as _Session  # noqa: PLC0415

    assert _Session is Session
```

- [ ] **Step 2: Run to confirm it fails**

```
uv run pytest tests/test_session.py::test_session_exported_from_package -v
```

Expected: `ImportError: cannot import name 'Session' from 'smagentic'`

- [ ] **Step 3: Add export to `smagentic/__init__.py`**

```python
# ruff: noqa F401
from smagentic.actions import StopAction, PendingAction, NextAction
from smagentic.agents import AcpAgent, Agent, CommonAgent
from smagentic.config import Config
from smagentic.context import TaskContext
from smagentic.messages import Message
from smagentic.providers import Provider
from smagentic.runner import Runner
from smagentic.session import Session
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, TaskStep
from smagentic.tool import Tool
from smagentic.toolbox import CommonToolbox, Toolbox
from smagentic.workflows import Workflow
```

- [ ] **Step 4: Run tests**

```
uv run pytest tests/test_session.py -v
```

Expected: all pass including the new export test.

- [ ] **Step 5: Run full suite**

```
uv run pytest -v
```

Expected: all pass.

- [ ] **Step 6: Lint and type-check**

```
uv run ruff check . --fix && uv run ruff format . && uv run ty check .
```

- [ ] **Step 7: Commit**

```
git add smagentic/__init__.py tests/test_session.py
git commit -m "feat: export Session from smagentic package"
```

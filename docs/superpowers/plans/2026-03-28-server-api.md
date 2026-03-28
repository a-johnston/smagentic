# Server API Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Expose the smagentic task runner as a lightweight HTTP daemon with endpoints to submit tasks, list tasks, and retrieve task status/results.

**Architecture:** Refactor `TaskResult` to carry a generic `Action` payload, wire the previously-stubbed `PendingAction` handling into `Worker`, then add a `smagentic/server/` subpackage (FastAPI + uvicorn) with a `TaskRegistry` that bridges the runner's result queue to HTTP responses.

**Tech Stack:** Python 3.14, pydantic v2, FastAPI, uvicorn, pytest + httpx (test client)

---

## File Map

| File | Change |
|---|---|
| `smagentic/task.py` | Remove `TaskResult`; remove `FinalizedTaskStep.into_result()` |
| `smagentic/actions.py` | Add `TaskResult`; add `StopAction.into_result()`, `PendingAction.into_result()` |
| `smagentic/store.py` | Fix save/load/list_pending to use pydantic serialization |
| `smagentic/runner.py` | Update imports; add `store` param to `start()`; fix worker PendingAction branch; add `collect_results` flag; update `Runner.run()` |
| `smagentic/workflows/workflow.py` | Replace `get_initial_step` with `process_initial_step(InitialTaskStep)` |
| `smagentic/workflows/fsm/fsm.py` | Implement `process_initial_step` |
| `smagentic/__init__.py` | Export `InitialTaskStep`, `TaskResult` from new location |
| `pyproject.toml` | Add `fastapi`, `uvicorn[standard]`, `httpx` deps |
| `smagentic/server/__init__.py` | Export `create_app` |
| `smagentic/server/app.py` | App factory, lifespan, `TaskRegistry`, result collection |
| `smagentic/server/routes.py` | All three API endpoints |
| `smagentic/server/__main__.py` | CLI entry point |
| `tests/test_runner.py` | Update `result.final_step` → `result.last_action.task` |
| `tests/test_server.py` | New: full server endpoint tests |

---

### Task 1: Move `TaskResult` to `actions.py` and add `into_result()` methods

`TaskResult` needs to hold a generic `Action` (`last_action`) rather than a `FinalizedTaskStep`. Moving it to `actions.py` avoids a circular import (`task.py` ← `actions.py` ← `task.py`).

**Files:**
- Modify: `smagentic/actions.py`
- Modify: `smagentic/task.py`
- Modify: `smagentic/runner.py`
- Modify: `smagentic/__init__.py`
- Modify: `tests/test_runner.py`

- [ ] **Step 1: Write failing test for new TaskResult shape**

Add to `tests/test_runner.py`:

```python
from smagentic.actions import StopAction, TaskResult  # new import location

@pytest.mark.asyncio
async def test_result_carries_stop_action():
    provider = MockProvider(responses=[make_transition_response("done", "output")])
    agent = Agent(name="agent", provider=provider, system_prompt="")
    workflow = StateMachineWorkflow(
        name="test_shape",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["done"], state_prompt=""),
            "done": TerminalState(),
        },
    )
    result = await Runner().run(workflow, "go")
    assert isinstance(result.last_action, StopAction)
    assert result.last_action.task.message == "done"
```

- [ ] **Step 2: Run test to verify it fails**

```bash
cd /Users/adam/code/smagentic2
python -m pytest tests/test_runner.py::test_result_carries_stop_action -v
```

Expected: `ImportError` or `AttributeError` — `TaskResult` not in `actions.py`, no `last_action`.

- [ ] **Step 3: Move TaskResult to actions.py and add into_result() methods**

Replace the contents of `smagentic/actions.py` with:

```python
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.task import FinalizedTaskStep, PendingTaskStep, TaskStatus


@dataclass
class SubWorkflow:
    node_id: str
    workflow: str
    message: str
    context: dict[str, Any] = field(default_factory=dict)


class Action(MagicModel):
    pass


class NextAction(Action):
    task: PendingTaskStep
    spawn: list[SubWorkflow] = Field(default_factory=list)


class PendingAction(Action):
    task: PendingTaskStep
    prompt: str
    transitions: list[str]

    def into_result(self) -> "TaskResult":
        return TaskResult(
            task_id=self.task.task_id,
            workflow_name=self.task.workflow_name,
            last_action=self,
            status=TaskStatus.PENDING_INPUT,
        )


class StopAction(Action):
    task: FinalizedTaskStep

    def into_result(self) -> "TaskResult":
        status = TaskStatus.ERROR if self.task.exception else TaskStatus.SUCCESS
        return TaskResult(
            task_id=self.task.task_id,
            workflow_name=self.task.workflow_name,
            last_action=self,
            status=status,
        )


class TaskResult(MagicModel):
    task_id: str
    workflow_name: str
    last_action: Action
    status: TaskStatus
```

- [ ] **Step 4: Remove TaskResult and into_result from task.py**

In `smagentic/task.py`, remove the `TaskResult` class entirely and remove the `into_result` method from `FinalizedTaskStep`. The file should no longer import anything from `actions.py`. Final `task.py`:

```python
from enum import Enum
from typing import Any, Literal, Self

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.util import format_exc, uuid_str


class TaskStatus(Enum):
    SUCCESS = 1
    ERROR = 2
    PENDING_INPUT = 3


class TaskStep(MagicModel):
    workflow_name: str
    state_name: str
    task_id: str = Field(default_factory=uuid_str)
    step_id: str = Field(default_factory=uuid_str)
    step: int = 0
    maybe_previous: FinalizedTaskStep | None = None

    @property
    def previous(self) -> FinalizedTaskStep:
        if not self.maybe_previous:
            raise ValueError("No previous step")
        return self.maybe_previous

    def short_id(self) -> str:
        return self.task_id[:8] + ":" + self.step_id[:8]


class PendingTaskStep(TaskStep):
    def get_context(self) -> dict[str, Any]:
        return self.previous.context

    def finalize(
        self,
        message: str,
        exception: BaseException | None = None,
        context_updates: dict[str, Any] | None = None,
    ) -> FinalizedTaskStep:
        dump = self.model_dump()
        dump.pop(self.get_class_discriminator(), None)
        return FinalizedTaskStep(
            **dump,
            message=message,
            exception=format_exc(exception),
            context={**self.get_context(), **(context_updates or {})},
        )


class FinalizedTaskStep(TaskStep):
    message: str
    exception: str | None = Field(default=None)
    context: dict[str, Any] = Field(default_factory=dict)

    def next_task(self, next_state_name: str) -> PendingTaskStep:
        return PendingTaskStep(
            task_id=self.task_id,
            workflow_name=self.workflow_name,
            state_name=next_state_name,
            step=self.step + 1,
            maybe_previous=self,
        )


class InitialTaskStep(FinalizedTaskStep):
    state_name: Literal[""] = Field(default="")

    @classmethod
    def create(
        cls,
        workflow_name: str,
        message: str,
        context: dict[str, Any] | None = None,
    ) -> Self:
        return cls(workflow_name=workflow_name, message=message, context=context or {})
```

- [ ] **Step 5: Update runner.py imports**

In `smagentic/runner.py`, change the `TaskResult` import from `smagentic.task` to `smagentic.actions`:

```python
from smagentic.actions import NextAction, PendingAction, StopAction, TaskResult
```

Remove `TaskResult` from the `smagentic.task` import line (keep `PendingTaskStep` there via `smagentic.queue`).

Also update the worker's `StopAction` branch and error path:

```python
    async def _process(self, task: PendingTaskStep) -> None:
        try:
            workflow = self.workflows[task.workflow_name]
        except KeyError as exc:
            msg = f"[{task.short_id()}] Unknown workflow '{task.workflow_name}'"
            log.error(msg)
            finalized = task.finalize(msg, exception=exc)
            await self.results.put(StopAction(task=finalized).into_result())
            return

        action = await workflow.process_step(task)
        if isinstance(action, NextAction):
            await self.queue.put(action.task)
        elif isinstance(action, PendingAction):
            log.info("[%s] paused at state '%s'", task.short_id(), task.state_name)
            # TODO: Write to pending store — wired in Task 3
        elif isinstance(action, StopAction):
            log.info("[%s] task complete (%d steps)", task.short_id(), task.step)
            await self.results.put(action.into_result())
```

- [ ] **Step 6: Update __init__.py**

In `smagentic/__init__.py`, add exports for the moved/new types:

```python
# ruff: noqa F401
from smagentic.actions import StopAction, TaskResult
from smagentic.agent import Agent
from smagentic.config import Config
from smagentic.context import TaskContext
from smagentic.messages import Message
from smagentic.providers import Provider
from smagentic.runner import Runner
from smagentic.task import FinalizedTaskStep, InitialTaskStep, PendingTaskStep, TaskStatus, TaskStep
from smagentic.tool import Tool
from smagentic.workflows import Workflow
```

- [ ] **Step 7: Update test_runner.py assertions**

In `tests/test_runner.py`, update all `result.final_step` references:

```python
from smagentic.actions import StopAction, TaskResult  # add to imports

# test_single_state_to_terminal:
assert result.status == TaskStatus.SUCCESS
assert isinstance(result.last_action, StopAction)
assert result.last_action.task.message == "done"
assert result.last_action.task.step == 2
assert result.last_action.task.previous.message == "Here is the output"
assert result.last_action.task.previous.step == 1

# test_revision_cycle:
assert result.status == TaskStatus.SUCCESS
assert result.last_action.task.step == 5
assert result.last_action.task.previous.message == "Approved: revised code"
```

- [ ] **Step 8: Run all runner tests**

```bash
python -m pytest tests/test_runner.py -v
```

Expected: all tests pass.

- [ ] **Step 9: Commit**

```bash
git add smagentic/actions.py smagentic/task.py smagentic/runner.py smagentic/__init__.py tests/test_runner.py
git commit -m "refactor: move TaskResult to actions.py, add into_result() on action types"
```

---

### Task 2: Replace `get_initial_step` with `process_initial_step`

**Files:**
- Modify: `smagentic/workflows/workflow.py`
- Modify: `smagentic/workflows/fsm/fsm.py`
- Modify: `smagentic/runner.py`

- [ ] **Step 1: Update the abstract Workflow interface**

Replace `smagentic/workflows/workflow.py` with:

```python
from abc import abstractmethod
from pathlib import Path

from smagentic.actions import Action
from smagentic.magic import NamedMagicModel
from smagentic.task import InitialTaskStep, PendingTaskStep


class Workflow(NamedMagicModel, abstract=True):
    description: str = ""

    def setup(self, task_id: str, scratch_base: Path) -> Path:
        scratch_dir = scratch_base / task_id
        scratch_dir.mkdir(parents=True, exist_ok=True)
        return scratch_dir

    @abstractmethod
    def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
        """Return the first pending step for the given initial step."""
        raise NotImplementedError

    @abstractmethod
    async def process_step(self, step: PendingTaskStep) -> Action:
        """Process the given step and return the resulting action."""
        raise NotImplementedError
```

- [ ] **Step 2: Update StateMachineWorkflow**

In `smagentic/workflows/fsm/fsm.py`, rename `get_initial_step` to `process_initial_step` and update its signature:

```python
def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
    return step.next_task(self.initial_state)
```

Remove the old `get_initial_step` method entirely. The import of `InitialTaskStep` is already present.

- [ ] **Step 3: Update Runner.run()**

In `smagentic/runner.py`, update `Runner.run()` to use the new interface:

```python
from smagentic.task import InitialTaskStep, PendingTaskStep  # add InitialTaskStep

async def run(
    self, workflow: Workflow, message: str, context: dict[str, Any] | None = None
) -> TaskResult:
    async with self.start(workflow):
        initial = InitialTaskStep.create(workflow_name=workflow.name, message=message, context=context)
        task = workflow.process_initial_step(initial)
        future = await self.submit(task)
        return await future
```

- [ ] **Step 4: Run all tests**

```bash
python -m pytest tests/ -v
```

Expected: all tests pass (runner tests use `Runner.run()` which now goes through `process_initial_step` internally).

- [ ] **Step 5: Commit**

```bash
git add smagentic/workflows/workflow.py smagentic/workflows/fsm/fsm.py smagentic/runner.py
git commit -m "refactor: replace get_initial_step with process_initial_step(InitialTaskStep)"
```

---

### Task 3: Fix TaskStore serialization and wire PendingAction handling

`TaskStore.save` incorrectly calls `dataclasses.asdict` on a pydantic model. `TaskStore.load` uses raw dict unpacking which loses nested type information. Both must use pydantic serialization. Then the worker's stubbed `PendingAction` branch is fully wired.

**Files:**
- Modify: `smagentic/store.py`
- Modify: `smagentic/runner.py`
- Test: `tests/test_runner.py`

- [ ] **Step 1: Write a failing test for TaskStore round-trip**

Add to `tests/test_runner.py`:

```python
import pytest
from smagentic.actions import PendingAction
from smagentic.store import TaskStore
from smagentic.task import PendingTaskStep
import tempfile, pathlib

def test_task_store_roundtrip():
    step = PendingTaskStep(workflow_name="wf", state_name="ask")
    action = PendingAction(task=step, prompt="What next?", transitions=["a", "b"])
    with tempfile.TemporaryDirectory() as d:
        store = TaskStore(directory=d)
        store.save(action)
        loaded = store.load(step.task_id)
    assert loaded.task.task_id == step.task_id
    assert loaded.task.workflow_name == "wf"
    assert loaded.prompt == "What next?"
    assert loaded.transitions == ["a", "b"]
```

- [ ] **Step 2: Run test to verify it fails**

```bash
python -m pytest tests/test_runner.py::test_task_store_roundtrip -v
```

Expected: `TypeError` — `asdict` called on non-dataclass.

- [ ] **Step 3: Fix TaskStore serialization**

Replace `smagentic/store.py` with:

```python
import contextlib
from pathlib import Path
import os

from smagentic.actions import PendingAction
from smagentic.magic import MagicModel

DEFAULT_STORE_DIR = Path(
    os.environ.get("SMAGENTIC_STORE_DIR", Path.home() / ".smagentic" / "tasks")
)


class TaskStore(MagicModel):
    """File-backed store for pending tasks waiting for user input.

    Each pending task is a JSON file named <task_id>.json under the store
    directory. The store directory defaults to ~/.smagentic/tasks/ but can be
    overridden via the SMAGENTIC_STORE_DIR environment variable.
    """

    def __init__(self, directory: Path | str | None = None) -> None:
        self._dir = Path(directory) if directory else DEFAULT_STORE_DIR
        self._dir.mkdir(parents=True, exist_ok=True)

    def save(self, pending: PendingAction) -> None:
        path = self._dir / f"{pending.task.task_id}.json"
        path.write_text(pending.model_dump_json(indent=2))

    def load(self, task_id: str) -> PendingAction:
        path = self._dir / f"{task_id}.json"
        if not path.exists():
            raise KeyError(f"No pending task '{task_id}'")
        return PendingAction.model_validate_json(path.read_text())

    def list_pending(self) -> list[PendingAction]:
        result = []
        for p in sorted(self._dir.glob("*.json"), key=lambda f: f.stat().st_mtime):
            with contextlib.suppress(Exception):
                result.append(PendingAction.model_validate_json(p.read_text()))
        return result

    def delete(self, task_id: str) -> None:
        (self._dir / f"{task_id}.json").unlink(missing_ok=True)

    def exists(self, task_id: str) -> bool:
        return (self._dir / f"{task_id}.json").exists()
```

- [ ] **Step 4: Run the roundtrip test**

```bash
python -m pytest tests/test_runner.py::test_task_store_roundtrip -v
```

Expected: PASS.

- [ ] **Step 5: Write failing test for PendingAction worker handling**

Add to `tests/test_runner.py`:

```python
from smagentic.actions import PendingAction
from smagentic.workflows.fsm import StateMachineWorkflow, UserState, AgentState, TerminalState
import tempfile

@pytest.mark.asyncio
async def test_pending_action_stored_and_result_emitted():
    provider = MockProvider(responses=[make_transition_response("ask_user", "first output")])
    agent = Agent(name="agent", provider=provider, system_prompt="")
    workflow = StateMachineWorkflow(
        name="test_pending",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, transitions=["ask_user"], state_prompt=""),
            "ask_user": UserState(prompt="What do you want?", transitions=["done"]),
            "done": TerminalState(),
        },
    )
    with tempfile.TemporaryDirectory() as d:
        from smagentic.store import TaskStore
        store = TaskStore(directory=d)
        runner = Runner()
        runner.start(workflow, store=store)
        initial = InitialTaskStep.create(workflow_name=workflow.name, message="start")
        pending_step = workflow.process_initial_step(initial)
        future = await runner.submit(pending_step)
        result = await future
        await runner.stop()

    assert result.status == TaskStatus.PENDING_INPUT
    assert isinstance(result.last_action, PendingAction)
    assert result.last_action.prompt == "What do you want?"
    assert result.last_action.transitions == ["done"]
    assert store.exists(result.task_id)
```

- [ ] **Step 6: Run test to verify it fails**

```bash
python -m pytest tests/test_runner.py::test_pending_action_stored_and_result_emitted -v
```

Expected: FAIL — `PendingAction` branch is still a TODO, no result emitted (future hangs or times out).

- [ ] **Step 7: Wire PendingAction in Worker and add store to Runner.start()**

Update `smagentic/runner.py`. Add `store` parameter to `Worker.__init__` and `Runner.start()`, implement the `PendingAction` branch, and add `collect_results` flag:

```python
import asyncio
import logging
from typing import TYPE_CHECKING, Any, Self

from pydantic import Field, PrivateAttr

from smagentic.actions import NextAction, PendingAction, StopAction, TaskResult
from smagentic.magic import MagicModel
from smagentic.queue import MemoryStateQueue, PendingTaskStep, StateQueue
from smagentic.store import TaskStore
from smagentic.task import InitialTaskStep
from smagentic.workflows import Workflow

if TYPE_CHECKING:
    pass

log = logging.getLogger(__name__)


class Worker:
    def __init__(
        self,
        workflows: dict[str, Workflow],
        queue: StateQueue,
        results: asyncio.Queue[TaskResult],
        store: TaskStore,
    ):
        self.workflows = workflows
        self.queue = queue
        self.results = results
        self.store = store

    async def run(self) -> None:
        while True:
            task = await self.queue.get()
            if task is None:
                break
            try:
                await self._process(task)
            except BaseException:
                log.exception("Unhandled error processing task %s", task.short_id())
            finally:
                await self.queue.mark_done(task)

    async def _process(self, task: PendingTaskStep) -> None:
        try:
            workflow = self.workflows[task.workflow_name]
        except KeyError as exc:
            msg = f"[{task.short_id()}] Unknown workflow '{task.workflow_name}'"
            log.error(msg)
            finalized = task.finalize(msg, exception=exc)
            await self.results.put(StopAction(task=finalized).into_result())
            return

        action = await workflow.process_step(task)
        if isinstance(action, NextAction):
            await self.queue.put(action.task)
        elif isinstance(action, PendingAction):
            log.info("[%s] paused at state '%s'", task.short_id(), task.state_name)
            self.store.save(action)
            await self.results.put(action.into_result())
        elif isinstance(action, StopAction):
            log.info("[%s] task complete (%d steps)", task.short_id(), task.step)
            await self.results.put(action.into_result())


class Runner(MagicModel):
    num_workers: int = Field(default=1)
    queue: StateQueue = Field(default_factory=MemoryStateQueue)

    _worker_tasks: list[asyncio.Task[None]] = PrivateAttr(default_factory=list)
    _pending: dict[str, asyncio.Future[TaskResult]] = PrivateAttr(default_factory=dict)
    _results: asyncio.Queue[TaskResult] = PrivateAttr(default_factory=asyncio.Queue)
    _collector_task: asyncio.Task[None] | None = PrivateAttr(default=None)

    async def __aenter__(self) -> Runner:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.stop()

    @property
    def started(self) -> bool:
        return len(self._worker_tasks) > 0

    def start(
        self,
        *workflows: Workflow,
        store: TaskStore | None = None,
        collect_results: bool = True,
    ) -> Self:
        _store = store or TaskStore()
        workflow_map = {workflow.name: workflow for workflow in workflows}
        if self.started:
            return self
        for _ in range(self.num_workers):
            worker = Worker(
                workflows=workflow_map,
                queue=self.queue,
                results=self._results,
                store=_store,
            )
            self._worker_tasks.append(asyncio.create_task(worker.run()))
        if collect_results:
            self._collector_task = asyncio.create_task(self._collect_results())
        return self

    async def stop(self) -> None:
        await self.queue.shutdown()
        await asyncio.gather(*self._worker_tasks, return_exceptions=True)
        if self._collector_task:
            self._collector_task.cancel()
        self._worker_tasks.clear()

    async def _collect_results(self) -> None:
        while True:
            result = await self._results.get()
            future = self._pending.pop(result.task_id, None)
            if future is not None and not future.done():
                future.set_result(result)

    async def submit(self, task: PendingTaskStep) -> asyncio.Future[TaskResult]:
        if not self.started:
            raise ValueError("Runner not started")
        future: asyncio.Future[TaskResult] = asyncio.get_running_loop().create_future()
        self._pending[task.task_id] = future
        await self.queue.put(task)
        return future

    async def run(
        self, workflow: Workflow, message: str, context: dict[str, Any] | None = None
    ) -> TaskResult:
        async with self.start(workflow):
            initial = InitialTaskStep.create(
                workflow_name=workflow.name, message=message, context=context
            )
            task = workflow.process_initial_step(initial)
            future = await self.submit(task)
            return await future
```

- [ ] **Step 8: Run all tests**

```bash
python -m pytest tests/ -v
```

Expected: all pass including new `test_pending_action_stored_and_result_emitted`.

- [ ] **Step 9: Commit**

```bash
git add smagentic/store.py smagentic/runner.py tests/test_runner.py
git commit -m "fix: TaskStore pydantic serialization, wire PendingAction handling in worker"
```

---

### Task 4: Server package scaffold, CLI, and config loading

**Files:**
- Modify: `pyproject.toml`
- Create: `smagentic/server/__init__.py`
- Create: `smagentic/server/app.py`
- Create: `smagentic/server/__main__.py`

- [ ] **Step 1: Add dependencies to pyproject.toml**

In `pyproject.toml`, add to `dependencies`:

```toml
dependencies = [
    "anthropic>=0.40.0",
    "fastapi>=0.115.0",
    "ollama>=0.4.0",
    "pydantic>=2.0.0",
    "pyyaml>=6.0",
    "rich>=13.0.0",
    "uvicorn[standard]>=0.32.0",
]
```

And add `httpx` to the dev group (needed for FastAPI `TestClient`):

```toml
[dependency-groups]
dev = [
    "httpx>=0.27.0",
    "ipython>=9.11.0",
    "pytest>=8.0.0",
    "pytest-asyncio>=0.23.0",
    "ruff>=0.15.5",
    "ty>=0.0.21",
]
```

- [ ] **Step 2: Install new deps**

```bash
uv sync
```

Expected: resolves without error, fastapi and uvicorn appear in the lock.

- [ ] **Step 3: Write failing test for config loading and workflow uniqueness**

Create `tests/test_server.py`:

```python
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from smagentic.server.app import create_app


def test_create_app_duplicate_workflow_names_raises(tmp_path):
    """Two configs with the same workflow name must fail at startup."""
    cfg_a = tmp_path / "a.yaml"
    cfg_b = tmp_path / "b.yaml"
    cfg_a.write_text("workflows:\n  state_machine:wf:\n    initial_state: done\n    states:\n      done:\n        type: terminal\n")
    cfg_b.write_text("workflows:\n  state_machine:wf:\n    initial_state: done\n    states:\n      done:\n        type: terminal\n")
    with pytest.raises(ValueError, match="Duplicate workflow name"):
        create_app([cfg_a, cfg_b])


def test_create_app_single_config(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("workflows:\n  state_machine:mywf:\n    initial_state: done\n    states:\n      done:\n        type: terminal\n")
    app = create_app([cfg])
    assert app is not None
```

- [ ] **Step 4: Run tests to verify they fail**

```bash
python -m pytest tests/test_server.py -v
```

Expected: `ImportError` — `smagentic.server` does not exist yet.

- [ ] **Step 5: Create server package files**

Create `smagentic/server/__init__.py`:

```python
from smagentic.server.app import create_app

__all__ = ["create_app"]
```

Create `smagentic/server/app.py`:

```python
import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from smagentic.actions import TaskResult
from smagentic.config import Config
from smagentic.runner import Runner
from smagentic.store import TaskStore
from smagentic.task import TaskStatus


class TaskRegistry:
    """In-memory registry tracking task status for all tasks submitted to the server."""

    def __init__(self) -> None:
        self._tasks: dict[str, dict[str, Any]] = {}

    def register(self, task_id: str, workflow_name: str, step: int) -> None:
        self._tasks[task_id] = {
            "task_id": task_id,
            "workflow_name": workflow_name,
            "status": "running",
            "step": step,
            "result": None,
        }

    def update(self, result: TaskResult) -> None:
        entry = self._tasks.get(result.task_id)
        if entry is None:
            return
        status_map = {
            TaskStatus.SUCCESS: "success",
            TaskStatus.ERROR: "error",
            TaskStatus.PENDING_INPUT: "pending_input",
        }
        entry["status"] = status_map[result.status]
        entry["step"] = result.last_action.task.step
        entry["result"] = result

    def get(self, task_id: str) -> dict[str, Any] | None:
        return self._tasks.get(task_id)

    def list_all(self) -> list[dict[str, Any]]:
        return list(self._tasks.values())

    def has(self, task_id: str) -> bool:
        return task_id in self._tasks


async def _collect_results(runner: Runner, registry: TaskRegistry) -> None:
    while True:
        result = await runner._results.get()
        registry.update(result)


def create_app(config_paths: list[Path], store_dir: Path | None = None) -> FastAPI:
    configs = [Config.load(Path(p)) for p in config_paths]

    # Build unified workflow map, enforcing name uniqueness
    workflows: dict[str, Any] = {}
    for config in configs:
        for workflow in config.workflows.values():
            if workflow.name in workflows:
                raise ValueError(
                    f"Duplicate workflow name {workflow.name!r} found across config files"
                )
            workflows[workflow.name] = workflow

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        store = TaskStore(directory=store_dir)
        runner = Runner()
        registry = TaskRegistry()
        runner.start(*workflows.values(), store=store, collect_results=False)
        collector = asyncio.create_task(_collect_results(runner, registry))
        app.state.runner = runner
        app.state.registry = registry
        app.state.workflows = workflows
        app.state.store = store
        yield
        collector.cancel()
        await runner.stop()

    app = FastAPI(title="smagentic", lifespan=lifespan)

    from smagentic.server import routes  # noqa: PLC0415
    app.include_router(routes.router)

    return app
```

Create `smagentic/server/__main__.py`:

```python
import argparse
from pathlib import Path

import uvicorn

from smagentic.server.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="smagentic HTTP server")
    parser.add_argument("configs", nargs="+", type=Path, help="Config file paths to load")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    args = parser.parse_args()

    app = create_app(args.configs)
    uvicorn.run(app, host=args.host, port=args.port)


main()
```

Create an empty `smagentic/server/routes.py` (to satisfy the import in `app.py`):

```python
from fastapi import APIRouter

router = APIRouter()
```

- [ ] **Step 6: Run config loading tests**

```bash
python -m pytest tests/test_server.py -v
```

Expected: both tests pass.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml smagentic/server/ tests/test_server.py
git commit -m "feat: add server package scaffold with config loading and TaskRegistry"
```

---

### Task 5: `POST /tasks` endpoint

**Files:**
- Modify: `smagentic/server/routes.py`
- Modify: `tests/test_server.py`

- [ ] **Step 1: Write failing tests for POST /tasks**

Add to `tests/test_server.py`:

```python
import pytest
from fastapi.testclient import TestClient
from smagentic.task import InitialTaskStep, PendingTaskStep


def _make_client(tmp_path) -> TestClient:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "workflows:\n"
        "  state_machine:simplewf:\n"
        "    initial_state: done\n"
        "    states:\n"
        "      done:\n"
        "        type: terminal\n"
    )
    app = create_app([cfg], store_dir=tmp_path / "store")
    return TestClient(app)


def test_post_tasks_new_task(tmp_path):
    client = _make_client(tmp_path)
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    resp = client.post("/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"})
    assert resp.status_code == 201
    assert resp.json()["task_id"] == step.task_id


def test_post_tasks_unknown_workflow(tmp_path):
    client = _make_client(tmp_path)
    step = InitialTaskStep.create(workflow_name="nope", message="hello")
    resp = client.post("/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"})
    assert resp.status_code == 404


def test_post_tasks_duplicate_task_id(tmp_path):
    client = _make_client(tmp_path)
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    body = step.model_dump_json()
    headers = {"content-type": "application/json"}
    client.post("/tasks", content=body, headers=headers)
    resp = client.post("/tasks", content=body, headers=headers)
    assert resp.status_code == 409


def test_post_tasks_resume_pending_step(tmp_path):
    client = _make_client(tmp_path)
    pending = PendingTaskStep(workflow_name="simplewf", state_name="done")
    resp = client.post(
        "/tasks",
        content=pending.model_dump_json(),
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 201
    assert resp.json()["task_id"] == pending.task_id
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_server.py::test_post_tasks_new_task tests/test_server.py::test_post_tasks_unknown_workflow -v
```

Expected: `404 Not Found` from FastAPI (route not defined yet).

- [ ] **Step 3: Implement POST /tasks**

Replace `smagentic/server/routes.py` with:

```python
from fastapi import APIRouter, HTTPException, Request

from smagentic.actions import TaskResult
from smagentic.runner import Runner
from smagentic.task import InitialTaskStep, PendingTaskStep, TaskStep
from smagentic.workflows import Workflow

from .app import TaskRegistry

router = APIRouter()


@router.post("/tasks", status_code=201)
async def submit_task(step: TaskStep, request: Request) -> dict[str, str]:
    runner: Runner = request.app.state.runner
    registry: TaskRegistry = request.app.state.registry
    workflows: dict[str, Workflow] = request.app.state.workflows

    if step.workflow_name not in workflows:
        raise HTTPException(status_code=404, detail=f"Unknown workflow {step.workflow_name!r}")

    if isinstance(step, InitialTaskStep):
        if registry.has(step.task_id):
            raise HTTPException(status_code=409, detail=f"Task {step.task_id!r} already exists")
        workflow = workflows[step.workflow_name]
        try:
            pending = workflow.process_initial_step(step)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        registry.register(step.task_id, step.workflow_name, step.step)
        await runner.queue.put(pending)
    elif isinstance(step, PendingTaskStep):
        if not registry.has(step.task_id):
            registry.register(step.task_id, step.workflow_name, step.step)
        await runner.queue.put(step)

    return {"task_id": step.task_id}
```

- [ ] **Step 4: Run POST /tasks tests**

```bash
python -m pytest tests/test_server.py -k "post_tasks" -v
```

Expected: all four pass.

- [ ] **Step 5: Commit**

```bash
git add smagentic/server/routes.py tests/test_server.py
git commit -m "feat: add POST /tasks endpoint"
```

---

### Task 6: `GET /tasks` and `GET /tasks/{task_id}` endpoints

**Files:**
- Modify: `smagentic/server/routes.py`
- Modify: `tests/test_server.py`

- [ ] **Step 1: Write failing tests**

Add to `tests/test_server.py`:

```python
import time


def test_get_tasks_empty(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/tasks")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_tasks_after_submit(tmp_path):
    client = _make_client(tmp_path)
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    client.post("/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"})
    resp = client.get("/tasks")
    assert resp.status_code == 200
    tasks = resp.json()
    assert len(tasks) == 1
    assert tasks[0]["task_id"] == step.task_id
    assert tasks[0]["workflow_name"] == "simplewf"
    assert tasks[0]["status"] in ("running", "success")


def test_get_task_by_id(tmp_path):
    client = _make_client(tmp_path)
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    client.post("/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"})
    resp = client.get(f"/tasks/{step.task_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["task_id"] == step.task_id
    assert "result" not in data or data.get("result") is None or data["status"] in ("success", "error")


def test_get_task_not_found(tmp_path):
    client = _make_client(tmp_path)
    resp = client.get("/tasks/nonexistent-id")
    assert resp.status_code == 404


def test_get_task_completed(tmp_path):
    """Submit a task to the terminal workflow and poll until success."""
    client = _make_client(tmp_path)
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    client.post("/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"})
    # Poll until terminal (TerminalState resolves synchronously via the worker)
    for _ in range(20):
        resp = client.get(f"/tasks/{step.task_id}")
        data = resp.json()
        if data["status"] in ("success", "error"):
            break
        time.sleep(0.05)
    assert data["status"] == "success"
    assert data["result"] is not None
    assert "pending_action" not in data
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
python -m pytest tests/test_server.py -k "get_task" -v
```

Expected: `404 Not Found` — routes not implemented yet.

- [ ] **Step 3: Implement GET endpoints**

Add to `smagentic/server/routes.py` (append after the existing `submit_task` route):

```python
from fastapi.responses import JSONResponse


@router.get("/tasks")
async def list_tasks(request: Request) -> list[dict]:
    registry: TaskRegistry = request.app.state.registry
    return [
        {
            "task_id": e["task_id"],
            "workflow_name": e["workflow_name"],
            "status": e["status"],
            "step": e["step"],
        }
        for e in registry.list_all()
    ]


@router.get("/tasks/{task_id}")
async def get_task(task_id: str, request: Request) -> JSONResponse:
    registry: TaskRegistry = request.app.state.registry
    entry = registry.get(task_id)
    if entry is None:
        raise HTTPException(status_code=404, detail=f"Task {task_id!r} not found")

    body: dict = {
        "task_id": entry["task_id"],
        "workflow_name": entry["workflow_name"],
        "status": entry["status"],
        "step": entry["step"],
    }

    result: TaskResult | None = entry["result"]
    if result is not None:
        if entry["status"] in ("success", "error"):
            body["result"] = result.model_dump()
        elif entry["status"] == "pending_input":
            body["result"] = result.model_dump()
            body["pending_action"] = result.last_action.model_dump()

    return JSONResponse(content=body)
```

- [ ] **Step 4: Run all server tests**

```bash
python -m pytest tests/test_server.py -v
```

Expected: all tests pass. The `test_get_task_completed` test polls with a short sleep and should resolve since `TerminalState` doesn't do async I/O.

- [ ] **Step 5: Run full test suite**

```bash
python -m pytest tests/ -v
```

Expected: all tests pass.

- [ ] **Step 6: Commit**

```bash
git add smagentic/server/routes.py tests/test_server.py
git commit -m "feat: add GET /tasks and GET /tasks/{task_id} endpoints"
```

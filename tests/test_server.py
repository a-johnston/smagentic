import asyncio
import json
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import pytest
import yaml
from fastapi import FastAPI
from fastapi.testclient import TestClient

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.server.app import create_app
from smagentic.server.routes import SubmitTaskArgs, WorkflowSummary
from smagentic.store import ContainerRecord, SqliteTaskStore
from smagentic.task import InitialTaskStep, Task
from smagentic.workflows import Workflow
from smagentic.workflows.fsm import StateMachineWorkflow
from tests.fakes.git import git
from tests.fakes.scripts import events, write_script

HEADERS = {"content-type": "application/json"}
DEFAULT_CONF = {
    "workflows": {
        "state_machine:simplewf": {
            "initial_state": "done",
            "states": {"terminal:done": {}},
        },
        "state_machine:slowwf": {
            "initial_state": "slow",
            "states": {
                "method:slow": {"fn": "tests.test_server.slowly", "to_state": "done"},
                "terminal:done": {},
            },
        },
        "state_machine:askwf": {
            "initial_state": "ask",
            "states": {
                "user:ask": {"prompt": "Which way?", "transitions": ["left", "right"]},
                "user:once": {"prompt": "Sure?", "transitions": ["left"]},
                "method:left": {"fn": "tests.test_server.say_left", "to_state": "once"},
                "terminal:right": {"prompt": "went right"},
            },
        },
    }
}


async def slowly(ctx) -> str:
    await asyncio.sleep(0.5)
    return "slow"


def say_left(ctx) -> str:
    return f"went left after {ctx.task.step.previous.message!r}"


def _write_config(path: Path, data: dict = DEFAULT_CONF) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def _make_app(tmp_path: Path, db_path: Path | None = None) -> FastAPI:
    return create_app([_write_config(tmp_path / "cfg.yaml")], db_path=db_path)


@pytest.fixture
def client(tmp_path) -> Iterable[TestClient]:
    with TestClient(_make_app(tmp_path)) as client:
        yield client


def _submit_task(client: TestClient, task: Task, overwrite: bool = False) -> Any:
    args = SubmitTaskArgs(task=task, overwrite=overwrite)
    return client.post("/tasks", content=args.model_dump_json(), headers=HEADERS)


def _poll[A: Action](client: TestClient, task_id: str, kind: type[A]) -> A:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        resp = client.get(f"/tasks/{task_id}")
        if resp.status_code == 200:
            action = Action.model_validate(resp.json())
            if isinstance(action, kind):
                return action
        time.sleep(0.05)
    pytest.fail(f"timed out waiting for {kind.__name__}")


def test_post_tasks_new_task(client: TestClient):
    task = Task.create(workflow_name="simplewf", message="hello")
    resp = _submit_task(client, task)
    assert resp.status_code == 201
    assert resp.json()["task_id"] == task.task_id


def test_post_tasks_unknown_workflow(client: TestClient):
    resp = _submit_task(client, Task.create(workflow_name="nope", message="hello"))
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Unknown workflow 'nope'"


def test_post_tasks_duplicate_task_id(client: TestClient):
    task = Task.create(workflow_name="simplewf", message="hello")
    _submit_task(client, task)
    _poll(client, task.task_id, StopAction)
    resp = _submit_task(client, task)
    assert resp.status_code == 409
    assert resp.json()["detail"] == f"Task {task.task_id!r} already exists"


def test_post_tasks_overwrite_duplicate_task_id(client: TestClient):
    task = Task.create(workflow_name="simplewf", message="hello")
    _submit_task(client, task)
    _poll(client, task.task_id, StopAction)
    resp = _submit_task(client, task, overwrite=True)
    assert resp.status_code == 201


def test_post_tasks_continue_previous_task(client: TestClient):
    task = Task.create(workflow_name="simplewf", message="init")
    first = task.map_step(lambda s: s.next_step("done")).map_step(lambda s: s.finalize("final"))
    next_task = first.map_step(lambda s: s.next_step("done"))

    assert _submit_task(client, first).status_code == 201
    assert _submit_task(client, next_task).status_code == 201
    action = _poll(client, next_task.task_id, StopAction)
    assert action.task.step.previous.message == "final"


def test_post_tasks_rejects_running_task(client: TestClient):
    task = Task.create(workflow_name="slowwf", message="go")
    assert _submit_task(client, task).status_code == 201
    pending = task.with_step(task.step.next_step("slow"))
    continuation = pending.map_step(lambda s: s.finalize("x").next_step("done"))
    resp = _submit_task(client, continuation)
    assert resp.status_code == 409
    assert resp.json()["detail"] == f"Task {task.task_id!r} is running"
    _poll(client, task.task_id, StopAction)


def test_post_tasks_overwrite_refuses_a_running_task(client: TestClient):
    task = Task.create(workflow_name="slowwf", message="go")
    assert _submit_task(client, task).status_code == 201
    resp = _submit_task(client, task, overwrite=True)
    assert resp.status_code == 409
    assert "cancel it first" in resp.json()["detail"]
    _poll(client, task.task_id, StopAction)


def test_post_finalized_step_finishes_the_task_and_wakes_its_parent(tmp_path: Path):
    conf = {
        "workflows": {
            **DEFAULT_CONF["workflows"],
            "state_machine:parentwf": {
                "initial_state": "dispatch",
                "states": {
                    "method:dispatch": {"fn": "tests.test_server.spawn_ask", "to_state": "done"},
                    "terminal:done": {},
                },
            },
        }
    }
    with TestClient(create_app([_write_config(tmp_path / "cfg.yaml", conf)])) as client:
        parent = Task.create(workflow_name="parentwf", message="go")
        _submit_task(client, parent)
        child = _poll_child(client, parent.task_id)
        waiting = _poll(client, child, PendingAction)
        # Finish the child by hand, as one would a stuck one.
        done = waiting.task.with_step(waiting.task.step.finalize("done by hand"))
        assert _submit_task(client, done).status_code == 201
        result = _poll(client, parent.task_id, StopAction)
    assert result.task.step.exception is None


async def spawn_ask(ctx) -> str:
    await ctx.app.run_workflow("askwf", "child", parent_task=ctx.task, base=None)
    return "dispatched"


def _poll_child(client: TestClient, parent_id: str) -> str:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        for t in client.get("/tasks").json():
            if t["parent_task_id"] == parent_id:
                return t["task_id"]
        time.sleep(0.05)
    pytest.fail("no child task")


def test_cancel_a_running_task(client: TestClient):
    task = Task.create(workflow_name="slowwf", message="go")
    _submit_task(client, task)
    resp = client.post(f"/tasks/{task.task_id}/cancel")
    assert resp.status_code == 200
    action = _poll(client, task.task_id, StopAction)
    assert "Cancelled" in action.task.step.message
    assert client.post(f"/tasks/{task.task_id}/cancel").status_code == 409
    assert client.post("/tasks/missing/cancel").status_code == 404


def test_release_a_stopped_tasks_nodes(tmp_path: Path):
    db_path = tmp_path / "tasks.db"
    task = Task.create(workflow_name="askwf", message="go").map_step(lambda s: s.next_step("ask"))
    record = ContainerRecord(
        task_id=task.task_id, environment="gone", role="r", instance="i", harness="h", workdir="/w"
    )
    pending = PendingAction(task=task, prompt="Which way?", transitions=["left", "right"])
    asyncio.run(_seed(db_path, pending, records=[record]))
    with TestClient(_make_app(tmp_path, db_path)) as client:
        resp = client.delete(f"/tasks/{task.task_id}/nodes")
        assert resp.status_code == 409  # Still in use: it waits for a reply
        client.post(f"/tasks/{task.task_id}/cancel")
        _poll(client, task.task_id, StopAction)
        assert client.delete(f"/tasks/{task.task_id}/nodes").status_code == 200
        assert client.get(f"/tasks/{task.task_id}/nodes").json() == []


def test_create_app_runs_the_given_number_of_workers(tmp_path: Path):
    app = create_app([_write_config(tmp_path / "cfg.yaml")], num_workers=3)
    with TestClient(app) as client:
        tasks = [Task.create(workflow_name="slowwf", message=str(i)) for i in range(3)]
        start = time.monotonic()
        for task in tasks:
            _submit_task(client, task)
        for task in tasks:
            _poll(client, task.task_id, StopAction)
    assert time.monotonic() - start < 1.2  # Three 0.5s steps at once, not one after another


def test_workflow_starting_at_user_state_waits(client: TestClient):
    task = Task.create(workflow_name="askwf", message="go")
    _submit_task(client, task)
    action = Action.model_validate(client.get(f"/tasks/{task.task_id}").json())
    assert isinstance(action, PendingAction)
    assert action.transitions == ["left", "right"]


def test_create_app_duplicate_workflow_names_raises(tmp_path: Path):
    cfg_a = _write_config(tmp_path / "a.yaml")
    cfg_b = _write_config(tmp_path / "b.yaml")
    with pytest.raises(ValueError, match="Duplicate workflow name"):
        create_app([cfg_a, cfg_b])


def test_create_app_checks_references(tmp_path: Path):
    data = {
        "workflows": {
            "state_machine:wf": {
                "initial_state": "a",
                "states": {
                    "agent:a": {"agent": "nobody", "environment": "work", "transitions": []}
                },
            }
        }
    }
    with pytest.raises(ValueError, match="unknown agent"):
        create_app([_write_config(tmp_path / "c.yaml", data)])


def test_get_tasks_empty(client: TestClient):
    resp = client.get("/tasks")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_tasks_after_submit(client: TestClient):
    task = Task.create(workflow_name="simplewf", message="hello")
    assert _submit_task(client, task).status_code == 201
    _poll(client, task.task_id, StopAction)
    tasks = client.get("/tasks").json()
    assert tasks == [
        {
            "task_id": task.task_id,
            "workflow_name": "simplewf",
            "status": "success",
            "state_name": "done",
            "parent_task_id": None,
        }
    ]


def test_get_task_not_found(client: TestClient):
    assert client.get("/tasks/nonexistent-id").status_code == 404


def test_get_task_completed_keeps_step_types(client: TestClient):
    task = Task.create(workflow_name="simplewf", message="hello")
    assert _submit_task(client, task).status_code == 201
    action = _poll(client, task.task_id, StopAction)
    assert action.task.step.state_name == "done"
    assert action.task.step.previous.message == "hello"
    assert isinstance(action.task.step.previous, InitialTaskStep)
    assert action.task.step.exception is None


def test_reply_continues_task(client: TestClient):
    task = Task.create(workflow_name="askwf", message="go")
    _submit_task(client, task)
    pending = _poll(client, task.task_id, PendingAction)
    assert isinstance(pending, PendingAction)
    assert pending.prompt == "Which way?"

    resp = client.post(
        f"/tasks/{task.task_id}/reply", json={"transition": "left", "message": "this way"}
    )
    assert resp.status_code == 200
    second = _poll(client, task.task_id, PendingAction)
    assert isinstance(second, PendingAction)
    assert second.prompt == "Sure?"
    assert second.task.step.previous.message == "went left after 'this way'"

    # A single transition is chosen for you.
    resp = client.post(f"/tasks/{task.task_id}/reply", json={"message": "again"})
    assert resp.status_code == 200


def test_reply_needs_a_transition_when_ambiguous(client: TestClient):
    task = Task.create(workflow_name="askwf", message="go")
    _submit_task(client, task)
    _poll(client, task.task_id, PendingAction)
    resp = client.post(f"/tasks/{task.task_id}/reply", json={"message": "?"})
    assert resp.status_code == 400
    assert "left, right" in resp.json()["detail"]
    resp = client.post(f"/tasks/{task.task_id}/reply", json={"transition": "up", "message": "?"})
    assert resp.status_code == 400
    assert "Illegal transition 'up'" in resp.json()["detail"]


def test_reply_409_when_not_pending(client: TestClient):
    task = Task.create(workflow_name="simplewf", message="hello")
    _submit_task(client, task)
    _poll(client, task.task_id, StopAction)
    resp = client.post(f"/tasks/{task.task_id}/reply", json={"message": "hi"})
    assert resp.status_code == 409
    assert "not pending (success)" in resp.json()["detail"]
    assert client.post("/tasks/missing/reply", json={"message": "hi"}).status_code == 404


async def _seed(db_path: Path, *actions: Action, records: Iterable[ContainerRecord] = ()) -> None:
    async with SqliteTaskStore(db_path) as store:
        for action in actions:
            await store.update(action)
        for record in records:
            await store.put_container(record)


def test_nodes_lists_container_records(tmp_path: Path):
    db_path = tmp_path / "tasks.db"
    task = Task.create(workflow_name="askwf", message="go").map_step(lambda s: s.next_step("ask"))
    record = ContainerRecord(
        task_id=task.task_id,
        environment="work",
        role="implement",
        instance="fake-1",
        harness="pi",
        workdir="/w",
    )
    pending = PendingAction(task=task, prompt="Which way?", transitions=["left", "right"])
    asyncio.run(_seed(db_path, pending, records=[record]))
    with TestClient(_make_app(tmp_path, db_path)) as client:
        resp = client.get(f"/tasks/{task.task_id}/nodes")
        assert resp.status_code == 200
        assert [ContainerRecord.model_validate(r) for r in resp.json()] == [record]
        assert client.get("/tasks/missing/nodes").status_code == 404


def test_restart_requeues_interrupted_tasks(tmp_path: Path):
    """Tasks left as NextAction in the store are requeued and completed on restart."""
    db_path = tmp_path / "tasks.db"
    task = Task.create(workflow_name="simplewf", message="hello")
    pending = task.with_step(task.step.next_step("done"))
    asyncio.run(_seed(db_path, NextAction(task=pending)))
    with TestClient(_make_app(tmp_path, db_path)) as client:
        action = _poll(client, pending.task_id, StopAction)
    assert action.task.step.state_name == "done"
    assert action.task.step.previous.message == "hello"
    assert action.task.step.exception is None


def test_tasks_persist_across_restarts(tmp_path: Path):
    db_path = tmp_path / "tasks.db"
    task = Task.create(workflow_name="simplewf", message="hello")
    with TestClient(_make_app(tmp_path, db_path)) as client:
        assert _submit_task(client, task).status_code == 201
        _poll(client, task.task_id, StopAction)
    with TestClient(_make_app(tmp_path, db_path)) as client:
        assert [t["task_id"] for t in client.get("/tasks").json()] == [task.task_id]


def test_get_workflows_lists_configured_workflows(client: TestClient):
    workflows = [WorkflowSummary.model_validate(x) for x in client.get("/workflows").json()]
    assert [w.name for w in workflows] == ["askwf", "simplewf", "slowwf"]
    assert workflows[0] == WorkflowSummary(name="askwf", description="")


def test_get_workflows_empty_when_none_configured(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("workflows: {}\n")
    with TestClient(create_app([cfg])) as c:
        assert c.get("/workflows").json() == []


def test_get_workflow_returns_full_dump(client: TestClient):
    resp = client.get("/workflows/simplewf")
    assert resp.status_code == 200
    wf = Workflow.model_validate(resp.json())
    assert isinstance(wf, StateMachineWorkflow)
    assert wf.initial_state == "done"
    assert "done" in wf.states


def test_get_workflow_not_found(client: TestClient):
    resp = client.get("/workflows/nonexistent")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Workflow 'nonexistent' not found"


COMMIT_HELLO = (
    "git checkout -q -B feat && printf 'def hello():\\n    return \"hello\"\\n' > hello.py"
    " && git add hello.py && git commit -qm 'Add hello'"
)


def test_implement_approve_land_through_the_daemon(tmp_path: Path, project: Path):
    implement = write_script(
        tmp_path / "scripts" / "implement.json",
        [
            [
                {"shell": COMMIT_HELLO},
                {
                    "call": "transition",
                    "args": {"to_state": "approve", "branch": "feat", "message": "added hello"},
                },
            ]
        ],
    )
    config = {
        "modules": ["tests.fakes.environment"],
        "agents": {"implementer": {"harness": "pi", "model": "m1"}},
        "environments": {
            "fake:work": {
                "project": str(project),
                "root": str(tmp_path / "containers"),
                "scripts": {"implement": str(implement)},
            }
        },
        "workflows": {
            "state_machine:mvp": {
                "initial_state": "implement",
                "states": {
                    "agent:implement": {
                        "agent": "implementer",
                        "environment": "work",
                        "transitions": ["approve"],
                        "prompt": "Implement the task.",
                    },
                    "user:approve": {"prompt": "Land it?", "transitions": ["land", "implement"]},
                    "method:land": {
                        "fn": "smagentic.workflows.fsm.land.land_latest",
                        "environment": "work",
                        "to_state": "done",
                        "error_state": "approve",
                    },
                    "terminal:done": {},
                },
            }
        },
    }
    app = create_app([_write_config(tmp_path / "mvp.yaml", config)], db_path=tmp_path / "t.db")
    base = git(project, "rev-parse", "HEAD")
    with TestClient(app) as client:
        task = Task.create(workflow_name="mvp", message="add a hello() function")
        assert _submit_task(client, task).status_code == 201
        pending = _poll(client, task.task_id, PendingAction)
        assert isinstance(pending, PendingAction)
        assert pending.task.base is not None
        assert (pending.task.base.name, pending.task.base.id) == ("main", base)
        assert [r["role"] for r in client.get(f"/tasks/{task.task_id}/nodes").json()] == [
            "implement"
        ]

        resp = client.post(f"/tasks/{task.task_id}/reply", json={"transition": "land"})
        assert resp.status_code == 200
        stop = _poll(client, task.task_id, StopAction)
        assert stop.task.step.exception is None
        assert stop.task.step.previous.message.startswith("Landed feat onto main at ")
        assert client.get(f"/tasks/{task.task_id}/nodes").json() == []

    assert git(project, "show", "main:hello.py").startswith("def hello():")
    assert "Implement the task." in events(implement, "prompt")[0]["text"]
    assert json.loads((tmp_path / "scripts" / "implement.json").read_text())


class GateWorkflow(Workflow, key="gate"):
    """Not a state machine: waits for one reply, then stops with it."""

    def process_initial_step(self, step):
        return step.next_step("gate")

    def submitted_action(self, task):
        if task.step.state_name == "gate":
            return PendingAction(task=task, prompt="Reply?", transitions=["end"])
        return NextAction(task=task)

    async def process_step(self, task):
        return StopAction(task=task.with_step(task.step.finalize(task.step.previous.message)))

    def apply_reply(self, task, transition, message):
        if transition not in (None, "end"):
            raise ValueError(f"no transition {transition!r}")
        return task.with_step(task.step.finalize(message).next_step("end"))


def test_reply_goes_through_the_workflow_interface(tmp_path: Path):
    config = _write_config(tmp_path / "cfg.yaml", {"workflows": {"gate:gatewf": {}}})
    with TestClient(create_app([config])) as client:
        task = Task.create(workflow_name="gatewf", message="go")
        _submit_task(client, task)
        _poll(client, task.task_id, PendingAction)
        bad = client.post(f"/tasks/{task.task_id}/reply", json={"transition": "x"})
        assert bad.status_code == 400
        resp = client.post(f"/tasks/{task.task_id}/reply", json={"message": "hi"})
        assert resp.status_code == 200, resp.text
        action = _poll(client, task.task_id, StopAction)
    assert action.task.step.message == "hi"

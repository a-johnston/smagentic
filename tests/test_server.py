import time
from collections.abc import Iterable
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from httpx import Response

from smagentic.actions import Action, NextAction, StopAction
from smagentic.server.app import create_app
from smagentic.server.routes import SubmitTaskArgs, WorkflowSummary
from smagentic.store import SqliteTaskStore
from smagentic.task import InitialTaskStep, PendingTaskStep, TaskStep
from smagentic.workflows import StateMachineWorkflow, Workflow

HEADERS = {"content-type": "application/json"}
DEFAULT_CONF = (
    "workflows:\n"
    "  state_machine:simplewf:\n"
    "    initial_state: done\n"
    "    states:\n"
    "      done:\n"
    "        type: terminal\n"
)


@pytest.fixture
def client(tmp_path) -> Iterable[TestClient]:
    with TestClient(_make_app(tmp_path)) as client:
        yield client


def _write_tmp_config(path: Path) -> Path:
    path.write_text(DEFAULT_CONF)
    return path


def _make_app(tmp_path: Path) -> FastAPI:
    cfg = _write_tmp_config(tmp_path / "cfg.yaml")
    return create_app([cfg])


def _submit_task(client: TestClient, task: TaskStep, overwrite: bool = False) -> Response:
    args = SubmitTaskArgs(task=task, overwrite=overwrite)
    return client.post("/tasks", content=args.model_dump_json(), headers=HEADERS)


def test_post_tasks_new_task(client: TestClient):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    resp = _submit_task(client, step)
    assert resp.status_code == 201
    assert resp.json()["task_id"] == step.task_id


def test_post_tasks_unknown_workflow(client: TestClient):
    step = InitialTaskStep.create(workflow_name="nope", message="hello")
    resp = _submit_task(client, step)
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Unknown workflow 'nope'"


def test_post_tasks_duplicate_task_id(client: TestClient):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    _submit_task(client, step)
    resp = _submit_task(client, step)
    assert resp.status_code == 409
    assert resp.json()["detail"] == f"Task {step.task_id!r} already exists"


def test_post_tasks_overwrite_duplicate_task_id(client: TestClient):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    _submit_task(client, step)
    resp = _submit_task(client, step, overwrite=True)
    assert resp.status_code == 201
    assert resp.json()["task_id"] == step.task_id


def test_post_tasks_continue_previous_task(client: TestClient):
    first = PendingTaskStep(workflow_name="simplewf", state_name="done").finalize("final")
    next = first.next_task("done")
    assert first.task_id == next.task_id

    resp = _submit_task(client, first)
    assert resp.status_code == 201
    assert resp.json()["task_id"] == first.task_id

    resp = _submit_task(client, next)
    assert resp.status_code == 201
    assert resp.json()["task_id"] == next.task_id


def test_create_app_duplicate_workflow_names_raises(tmp_path: Path):
    cfg_a = _write_tmp_config(tmp_path / "a.yaml")
    cfg_b = _write_tmp_config(tmp_path / "b.yaml")
    with pytest.raises(ValueError, match="Duplicate workflow name"):
        create_app([cfg_a, cfg_b])


def test_get_tasks_empty(client: TestClient):
    resp = client.get("/tasks")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_tasks_after_submit(client: TestClient):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    assert _submit_task(client, step).status_code == 201
    client.post("/tasks", content=step.model_dump_json(), headers=HEADERS)
    resp = client.get("/tasks")
    assert resp.status_code == 200
    tasks = resp.json()
    assert len(tasks) == 1
    assert tasks[0]["task_id"] == step.task_id
    assert tasks[0]["workflow_name"] == "simplewf"
    assert tasks[0]["status"] in ("running", "success")


def test_get_task_not_found(client: TestClient):
    resp = client.get("/tasks/nonexistent-id")
    assert resp.status_code == 404


def _poll_until_stop(client: TestClient, endpoint: str) -> StopAction:
    for _ in range(20):
        resp = client.get(endpoint)
        action = Action.model_validate(resp.json())
        if isinstance(action, StopAction):
            return action
        time.sleep(0.05)
    pytest.fail("timed out waiting for task to complete")


def test_get_task_completed(client: TestClient):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    assert _submit_task(client, step).status_code == 201
    # Poll until terminal (TerminalState resolves synchronously via the worker)
    action = _poll_until_stop(client, f"/tasks/{step.task_id}")
    assert action.task.state_name == "done"
    assert action.task.previous.message == "hello"
    assert action.task.exception is None


async def test_server_requeues_interrupted_tasks(tmp_path: Path):
    """Tasks left as NextAction in the store are requeued and completed on restart."""
    db_path = tmp_path / "tasks.db"
    initial = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    pending = initial.next_task("done")
    async with SqliteTaskStore(db_path) as store:
        await store.update(NextAction(task=pending))

    cfg = _write_tmp_config(tmp_path / "cfg.yaml")
    app = create_app([cfg], db_path=db_path)
    with TestClient(app) as client:
        action = _poll_until_stop(client, f"/tasks/{pending.task_id}")
    assert action.task.state_name == "done"
    assert action.task.previous.message == "hello"
    assert action.task.exception is None


def test_get_workflows_lists_configured_workflows(client: TestClient):
    resp = client.get("/workflows")
    assert resp.status_code == 200
    workflows = [WorkflowSummary.model_validate(x) for x in resp.json()]
    assert workflows == [WorkflowSummary(name="simplewf", description="")]


def test_get_workflows_empty_when_none_configured(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("workflows: {}\n")
    with TestClient(create_app([cfg])) as c:
        resp = c.get("/workflows")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_workflow_returns_full_dump(client: TestClient):
    resp = client.get("/workflows/simplewf")
    assert resp.status_code == 200
    wf = Workflow.model_validate(resp.json())
    assert isinstance(wf, StateMachineWorkflow)
    assert wf.name == "simplewf"
    assert wf.initial_state == "done"
    assert "done" in wf.states


def test_get_workflow_not_found(client: TestClient):
    resp = client.get("/workflows/nonexistent")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Workflow 'nonexistent' not found"


def test_get_tasks_with_sqlite_store(tmp_path: Path):
    """Server wired with SqliteTaskStore persists tasks correctly."""
    db_path = tmp_path / "tasks.db"
    cfg = _write_tmp_config(tmp_path / "cfg.yaml")
    app = create_app([cfg], db_path=db_path)

    with TestClient(app) as client:
        step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
        assert _submit_task(client, step).status_code == 201
        resp = client.get("/tasks")

    assert resp.status_code == 200
    tasks = resp.json()
    assert len(tasks) == 1
    assert tasks[0]["task_id"] == step.task_id
    assert db_path.exists()

import time
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from smagentic.actions import Action, StopAction
from smagentic.server.app import create_app
from smagentic.task import InitialTaskStep, PendingTaskStep


def _make_app(tmp_path: Path) -> FastAPI:
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "workflows:\n"
        "  state_machine:simplewf:\n"
        "    initial_state: done\n"
        "    states:\n"
        "      done:\n"
        "        type: terminal\n"
    )
    return create_app([cfg])


def test_post_tasks_new_task(tmp_path: Path):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.post(
            "/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"}
        )
    assert resp.status_code == 201
    assert resp.json()["task_id"] == step.task_id


def test_post_tasks_unknown_workflow(tmp_path: Path):
    step = InitialTaskStep.create(workflow_name="nope", message="hello")
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.post(
            "/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"}
        )
    assert resp.status_code == 404


def test_post_tasks_duplicate_task_id(tmp_path: Path):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    body = step.model_dump_json()
    headers = {"content-type": "application/json"}
    with TestClient(_make_app(tmp_path)) as client:
        client.post("/tasks", content=body, headers=headers)
        resp = client.post("/tasks", content=body, headers=headers)
    assert resp.status_code == 409


def test_post_tasks_resume_pending_step(tmp_path: Path):
    pending = PendingTaskStep(workflow_name="simplewf", state_name="done")
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.post(
            "/tasks",
            content=pending.model_dump_json(),
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 201
    assert resp.json()["task_id"] == pending.task_id


def test_create_app_duplicate_workflow_names_raises(tmp_path: Path):
    """Two configs with the same workflow name must fail at startup."""
    cfg_a = tmp_path / "a.yaml"
    cfg_b = tmp_path / "b.yaml"
    cfg_a.write_text(
        "workflows:\n  state_machine:wf:\n    initial_state: done\n    states:\n      done:\n        type: terminal\n"
    )
    cfg_b.write_text(
        "workflows:\n  state_machine:wf:\n    initial_state: done\n    states:\n      done:\n        type: terminal\n"
    )
    with pytest.raises(ValueError, match="Duplicate workflow name"):
        create_app([cfg_a, cfg_b])


def test_create_app_single_config(tmp_path: Path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "workflows:\n  state_machine:mywf:\n    initial_state: done\n    states:\n      done:\n        type: terminal\n"
    )
    app = create_app([cfg])
    assert app is not None


def test_get_tasks_empty(tmp_path: Path):
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.get("/tasks")
    assert resp.status_code == 200
    assert resp.json() == []


def test_get_tasks_after_submit(tmp_path: Path):
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
        client.post(
            "/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"}
        )
        resp = client.get("/tasks")
    assert resp.status_code == 200
    tasks = resp.json()
    assert len(tasks) == 1
    assert tasks[0]["task_id"] == step.task_id
    assert tasks[0]["workflow_name"] == "simplewf"
    assert tasks[0]["status"] in ("running", "success")


def test_get_task_by_id(tmp_path: Path):
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
        client.post(
            "/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"}
        )
        resp = client.get(f"/tasks/{step.task_id}")
    assert resp.status_code == 200
    action = Action.model_validate(resp.json())
    assert isinstance(action, StopAction)
    assert action.task.previous == step
    assert action.task.workflow_name == "simplewf"
    assert action.task.state_name == "done"


def test_get_task_not_found(tmp_path: Path):
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        resp = client.get("/tasks/nonexistent-id")
    assert resp.status_code == 404


def test_get_task_completed(tmp_path: Path):
    """Submit a task to the terminal workflow and poll until success."""
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
        client.post(
            "/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"}
        )
        # Poll until terminal (TerminalState resolves synchronously via the worker)
        action: Action | None = None
        for _ in range(20):
            resp = client.get(f"/tasks/{step.task_id}")
            action = Action.model_validate(resp.json())
            if isinstance(action, StopAction):
                break
            time.sleep(0.05)
        else:
            pytest.fail("timed out waiting for task to complete")
    assert action.task.state_name == "done"
    assert action.task.previous.message == "hello"
    assert action.task.exception is None

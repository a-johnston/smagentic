
import pytest
from fastapi.testclient import TestClient

from smagentic.server.app import create_app
from smagentic.task import InitialTaskStep, PendingTaskStep


def _make_app(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(
        "workflows:\n"
        "  state_machine:simplewf:\n"
        "    initial_state: done\n"
        "    states:\n"
        "      done:\n"
        "        type: terminal\n"
    )
    return create_app([cfg], store_dir=tmp_path / "store")


def test_post_tasks_new_task(tmp_path):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.post("/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"})
    assert resp.status_code == 201
    assert resp.json()["task_id"] == step.task_id


def test_post_tasks_unknown_workflow(tmp_path):
    step = InitialTaskStep.create(workflow_name="nope", message="hello")
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.post("/tasks", content=step.model_dump_json(), headers={"content-type": "application/json"})
    assert resp.status_code == 404


def test_post_tasks_duplicate_task_id(tmp_path):
    step = InitialTaskStep.create(workflow_name="simplewf", message="hello")
    body = step.model_dump_json()
    headers = {"content-type": "application/json"}
    with TestClient(_make_app(tmp_path)) as client:
        client.post("/tasks", content=body, headers=headers)
        resp = client.post("/tasks", content=body, headers=headers)
    assert resp.status_code == 409


def test_post_tasks_resume_pending_step(tmp_path):
    pending = PendingTaskStep(workflow_name="simplewf", state_name="done")
    with TestClient(_make_app(tmp_path)) as client:
        resp = client.post(
            "/tasks",
            content=pending.model_dump_json(),
            headers={"content-type": "application/json"},
        )
    assert resp.status_code == 201
    assert resp.json()["task_id"] == pending.task_id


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

"""The MVP end to end, with real harnesses in real devbox containers.

Opt-in, since it creates containers and spends model time:

    SMAGENTIC_ACCEPTANCE=1 uv run pytest tests/acceptance -q -s
"""

import os
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from smagentic.actions import Action, NextAction, PendingAction, StopAction
from smagentic.server.app import create_app
from smagentic.server.routes import SubmitTaskArgs
from smagentic.task import Task
from tests.fakes.git import git, init_repo

pytestmark = pytest.mark.skipif(
    os.environ.get("SMAGENTIC_ACCEPTANCE") != "1", reason="set SMAGENTIC_ACCEPTANCE=1 to run"
)

EXAMPLE = Path(__file__).parent.parent.parent / "examples" / "implement_review_approve.yaml"
TASK = "Add a `hello()` function to hello.py that returns 'hello'."


def _wait_for[A: Action](client: TestClient, task_id: str, kind: type[A], timeout: float) -> A:
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        action = Action.model_validate(client.get(f"/tasks/{task_id}").json())
        step = (type(action).__name__, action.task.step.state_name)
        if step != last:
            print(f"[{time.strftime('%X')}] {step[0]} at {step[1]!r}", flush=True)
            last = step
        if isinstance(action, kind):
            return action
        if not isinstance(action, NextAction):
            pytest.fail(f"expected {kind.__name__}, got {action.model_dump_json(indent=2)}")
        time.sleep(2)
    pytest.fail(f"timed out waiting for {kind.__name__}")


def test_implement_review_approve_land(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    project = init_repo(tmp_path / "hello-project")
    monkeypatch.setenv("PROJECT", str(project))
    app = create_app([EXAMPLE], db_path=tmp_path / "tasks.db")
    with TestClient(app) as client:
        task = Task.create(workflow_name="implement_review_approve", message=TASK)
        args = SubmitTaskArgs(task=task)
        resp = client.post(
            "/tasks", content=args.model_dump_json(), headers={"content-type": "application/json"}
        )
        assert resp.status_code == 201, resp.text

        pending = _wait_for(client, task.task_id, PendingAction, timeout=30 * 60)
        assert pending.task.step.state_name == "approve"
        print(f"Review: {pending.task.step.previous.message}")
        assert client.get(f"/tasks/{task.task_id}/nodes").json(), "expected live containers"

        resp = client.post(f"/tasks/{task.task_id}/reply", json={"transition": "land"})
        assert resp.status_code == 200, resp.text
        stop = _wait_for(client, task.task_id, StopAction, timeout=5 * 60)
        assert stop.task.step.exception is None, stop.task.step.exception
        assert stop.task.step.state_name == "done"

        assert "hello" in git(project, "show", "main:hello.py")
        assert client.get(f"/tasks/{task.task_id}/nodes").json() == []

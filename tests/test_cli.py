import json
from unittest.mock import MagicMock, patch

import pytest


def _make_args(url="http://localhost:8000", **kwargs):
    args = MagicMock()
    args.url = url
    for k, v in kwargs.items():
        setattr(args, k, v)
    return args


def test_url_default(monkeypatch):
    monkeypatch.delenv("SMAGENTIC_URL", raising=False)
    from smagentic import cli

    parser = cli._make_client_parser()
    args = parser.parse_args([])
    assert args.url == "http://localhost:8000"


def test_url_from_env(monkeypatch):
    monkeypatch.setenv("SMAGENTIC_URL", "http://myserver:9000")
    from smagentic import cli

    parser = cli._make_client_parser()
    args = parser.parse_args([])
    assert args.url == "http://myserver:9000"


def test_url_flag_overrides_env(monkeypatch):
    monkeypatch.setenv("SMAGENTIC_URL", "http://myserver:9000")
    from smagentic import cli

    parser = cli._make_client_parser()
    args = parser.parse_args(["--url", "http://other:1234"])
    assert args.url == "http://other:1234"


def test_handle_workflows_calls_correct_endpoint():
    from smagentic.cli import handle_workflows

    mock_resp = MagicMock()
    mock_resp.json.return_value = [{"name": "wf1", "description": "A workflow"}]

    with patch("niquests.get", return_value=mock_resp) as mock_get:
        handle_workflows(_make_args())
        mock_get.assert_called_once_with("http://localhost:8000/workflows")
        mock_resp.raise_for_status.assert_called_once()


def test_handle_workflow_calls_correct_endpoint():
    from smagentic.cli import handle_workflow

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"name": "wf1", "type": "state_machine"}

    with patch("niquests.get", return_value=mock_resp) as mock_get:
        handle_workflow(_make_args(name="wf1"))
        mock_get.assert_called_once_with("http://localhost:8000/workflows/wf1")
        mock_resp.raise_for_status.assert_called_once()


def test_handle_tasks_calls_correct_endpoint():
    from smagentic.cli import handle_tasks

    mock_resp = MagicMock()
    mock_resp.json.return_value = [
        {"task_id": "abc", "workflow_name": "wf1", "status": "running", "step": 1}
    ]

    with patch("niquests.get", return_value=mock_resp) as mock_get:
        handle_tasks(_make_args())
        mock_get.assert_called_once_with("http://localhost:8000/tasks")
        mock_resp.raise_for_status.assert_called_once()


def test_handle_task_calls_correct_endpoint():
    from smagentic.cli import handle_task

    mock_resp = MagicMock()
    mock_resp.json.return_value = {
        "type": "stop",
        "task": {
            "step": {
                "type": "finalized",
                "state_name": "done",
                "message": "ok",
            },
            "workflow_name": "wf1",
        },
    }

    with patch("niquests.get", return_value=mock_resp) as mock_get:
        handle_task(_make_args(task_id="abc123"))
        mock_get.assert_called_once_with("http://localhost:8000/tasks/abc123")
        mock_resp.raise_for_status.assert_called_once()


def test_parse_kv_valid():
    from smagentic.cli import _parse_kv

    assert _parse_kv("foo=bar") == ("foo", "bar")


def test_parse_kv_value_contains_equals():
    from smagentic.cli import _parse_kv

    assert _parse_kv("url=http://x=y") == ("url", "http://x=y")


def test_parse_kv_no_equals_raises():
    import argparse

    from smagentic.cli import _parse_kv

    with pytest.raises(argparse.ArgumentTypeError):
        _parse_kv("noequals")


def test_handle_run_posts_initial_task_step():
    from smagentic.cli import handle_run

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"task_id": "abc123"}

    with patch("niquests.post", return_value=mock_resp) as mock_post:
        handle_run(_make_args(workflow="my-wf", message="hello", context=[]))
        mock_resp.raise_for_status.assert_called_once()
        call_args = mock_post.call_args
        assert call_args[0][0] == "http://localhost:8000/tasks"
        payload = json.loads(call_args[1]["data"])
        assert payload["task"]["step"]["type"] == "initial"
        assert payload["task"]["workflow_name"] == "my-wf"
        assert payload["task"]["step"]["message"] == "hello"
        assert payload["task"]["context"] == {}


def test_handle_run_passes_context():
    from smagentic.cli import handle_run

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"task_id": "abc123"}

    with patch("niquests.post", return_value=mock_resp) as mock_post:
        handle_run(_make_args(workflow="wf", message="hi", context=[("key", "val")]))
        payload = json.loads(mock_post.call_args[1]["data"])
        assert payload["task"]["context"] == {"key": "val"}


def test_handle_permissions_calls_correct_endpoint():
    from smagentic.cli import handle_permissions

    mock_resp = MagicMock()
    mock_resp.json.return_value = []

    with patch("niquests.get", return_value=mock_resp) as mock_get:
        handle_permissions(_make_args())
        mock_get.assert_called_once_with("http://localhost:8000/permissions")
        mock_resp.raise_for_status.assert_called_once()


def _make_permission_prompt_json(tool_call_id: str) -> dict:
    return {
        "task_id": "task-1",
        "tool_call_id": tool_call_id,
        "request": {
            "title": "Read file",
            "permission": {"rules": [{"type": "permission_kind", "kind": "read"}]},
        },
        "role": "agent",
    }


def test_handle_permit_posts_allow():
    from smagentic.cli import handle_permit

    mock_get_resp = MagicMock()
    mock_get_resp.json.return_value = [_make_permission_prompt_json("tc-1")]
    mock_post_resp = MagicMock()

    with (
        patch("niquests.get", return_value=mock_get_resp),
        patch("niquests.post", return_value=mock_post_resp) as mock_post,
    ):
        handle_permit(_make_args(tool_call_id="tc-1", decision="yes", persist=False))
        mock_post.assert_called_once()
        body = json.loads(mock_post.call_args[1]["data"])
        assert body["persist"] is False
        assert body["permission"]["allowed"] is True
        mock_post_resp.raise_for_status.assert_called_once()


def test_handle_permit_posts_deny():
    from smagentic.cli import handle_permit

    mock_get_resp = MagicMock()
    mock_get_resp.json.return_value = [_make_permission_prompt_json("tc-2")]
    mock_post_resp = MagicMock()

    with (
        patch("niquests.get", return_value=mock_get_resp),
        patch("niquests.post", return_value=mock_post_resp) as mock_post,
    ):
        handle_permit(_make_args(tool_call_id="tc-2", decision="no", persist=True))
        body = json.loads(mock_post.call_args[1]["data"])
        assert body["persist"] is True
        assert body["permission"]["allowed"] is False


def test_handle_reply_single_transition_auto_selected():
    from smagentic.actions import PendingAction
    from smagentic.cli import handle_reply
    from smagentic.task import PendingTaskStep, Task

    pending = Task(step=PendingTaskStep(state_name="ask"), workflow_name="wf", task_id="t1")
    action = PendingAction(task=pending, prompt="What?", transitions=["done"])

    get_resp = MagicMock()
    get_resp.json.return_value = action.model_dump()
    post_resp = MagicMock()
    post_resp.json.return_value = {"task_id": "t1"}

    with (
        patch("niquests.get", return_value=get_resp),
        patch("niquests.post", return_value=post_resp) as mock_post,
    ):
        handle_reply(_make_args(task_id="t1", message="yes", transition=None))
        payload = json.loads(mock_post.call_args[1]["data"])
        assert payload["task"]["step"]["state_name"] == "done"
        assert payload["task"]["step"]["maybe_previous"]["message"] == "yes"


def test_handle_reply_explicit_transition():
    from smagentic.actions import PendingAction
    from smagentic.cli import handle_reply
    from smagentic.task import PendingTaskStep, Task

    pending = Task(step=PendingTaskStep(state_name="ask"), workflow_name="wf", task_id="t1")
    action = PendingAction(task=pending, prompt="What?", transitions=["yes", "no"])

    get_resp = MagicMock()
    get_resp.json.return_value = action.model_dump()
    post_resp = MagicMock()
    post_resp.json.return_value = {"task_id": "t1"}

    with (
        patch("niquests.get", return_value=get_resp),
        patch("niquests.post", return_value=post_resp) as mock_post,
    ):
        handle_reply(_make_args(task_id="t1", message="go ahead", transition="yes"))
        payload = json.loads(mock_post.call_args[1]["data"])
        assert payload["task"]["step"]["state_name"] == "yes"


def test_handle_reply_bad_transition_exits():
    from smagentic.actions import PendingAction
    from smagentic.cli import handle_reply
    from smagentic.task import PendingTaskStep, Task

    pending = Task(step=PendingTaskStep(state_name="ask"), workflow_name="wf", task_id="t1")
    action = PendingAction(task=pending, prompt="What?", transitions=["yes", "no"])

    get_resp = MagicMock()
    get_resp.json.return_value = action.model_dump()

    with patch("niquests.get", return_value=get_resp), pytest.raises(SystemExit):
        handle_reply(_make_args(task_id="t1", message="go", transition="maybe"))


def test_handle_host_calls_uvicorn(tmp_path):
    from smagentic.cli import handle_host

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("workflows: {}\n")

    with patch("uvicorn.run") as mock_run, patch("smagentic.server.app.create_app") as mock_create:
        mock_create.return_value = MagicMock()
        handle_host(_make_args(configs=[cfg], host="127.0.0.1", port=8000, db_path=None))
        mock_create.assert_called_once_with([cfg], db_path=None)
        mock_run.assert_called_once()
        assert mock_run.call_args[1]["host"] == "127.0.0.1"
        assert mock_run.call_args[1]["port"] == 8000


def test_handle_reply_not_pending_exits():
    from smagentic.actions import StopAction
    from smagentic.cli import handle_reply
    from smagentic.task import FinalizedTaskStep, Task

    finalized = Task(
        step=FinalizedTaskStep(state_name="done", message="done"),
        workflow_name="wf",
        task_id="t1",
    )
    action = StopAction(task=finalized)

    get_resp = MagicMock()
    get_resp.json.return_value = action.model_dump()

    with patch("niquests.get", return_value=get_resp), pytest.raises(SystemExit):
        handle_reply(_make_args(task_id="t1", message="hi", transition="done"))

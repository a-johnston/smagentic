import json
from unittest.mock import MagicMock, patch

import pytest

from smagentic.messages import PermissionPrompt
from smagentic.task import _MODEL_CONTEXT_KEY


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
            "type": "finalized",
            "workflow_name": "wf1",
            "state_name": "done",
            "message": "ok",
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
        assert payload["task"]["type"] == "initial"
        assert payload["task"]["workflow_name"] == "my-wf"
        assert payload["task"]["message"] == "hello"
        assert payload["task"]["context"] == {}


def test_handle_run_passes_context():
    from smagentic.cli import handle_run

    mock_resp = MagicMock()
    mock_resp.json.return_value = {"task_id": "abc123"}

    with patch("niquests.post", return_value=mock_resp) as mock_post:
        handle_run(_make_args(workflow="wf", message="hi", context=[("key", "val")]))
        payload = json.loads(mock_post.call_args[1]["data"])
        assert payload["task"]["context"] == {"key": "val"}


def test_handle_reply_permission_allow():
    from smagentic.actions import PermissionAction
    from smagentic.cli import handle_reply
    from smagentic.permissions import ExecutePermission
    from smagentic.task import PendingTaskStep

    pending = PendingTaskStep(workflow_name="wf", state_name="work", task_id="t1")
    action = PermissionAction(
        task=pending,
        prompt=PermissionPrompt(
            title="foo",
            permission=ExecutePermission(allowed=False),
            tool_call_id="tc-1",
        ),
        role="worker",
    )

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
        task = payload["task"]
        assert task["state_name"] == "work"
        models = task["context"][_MODEL_CONTEXT_KEY]
        reentry = models["smagentic.agents.agent.PermissionAgentReentry"]
        assert reentry["tool_call_id"] == "tc-1"
        assert reentry["allowed"] is True
        perms = task["role_permissions"]["worker"]["permissions"]
        assert len(perms) == 1
        assert perms[0]["allowed"] is True


def test_handle_reply_permission_deny():
    from smagentic.actions import PermissionAction
    from smagentic.cli import handle_reply
    from smagentic.permissions import ExecutePermission
    from smagentic.task import PendingTaskStep

    pending = PendingTaskStep(workflow_name="wf", state_name="work", task_id="t1")
    action = PermissionAction(
        task=pending,
        prompt=PermissionPrompt(
            title="foo",
            permission=ExecutePermission(allowed=False),
            tool_call_id="tc-2",
        ),
        role="worker",
    )

    get_resp = MagicMock()
    get_resp.json.return_value = action.model_dump()
    post_resp = MagicMock()
    post_resp.json.return_value = {"task_id": "t1"}

    with (
        patch("niquests.get", return_value=get_resp),
        patch("niquests.post", return_value=post_resp) as mock_post,
    ):
        handle_reply(_make_args(task_id="t1", message="no", transition=None))
        payload = json.loads(mock_post.call_args[1]["data"])
        models = payload["task"]["context"][_MODEL_CONTEXT_KEY]
        reentry = models["smagentic.agents.agent.PermissionAgentReentry"]
        assert reentry["tool_call_id"] == "tc-2"
        assert reentry["allowed"] is False


def test_handle_reply_single_transition_auto_selected():
    from smagentic.actions import PendingAction
    from smagentic.cli import handle_reply
    from smagentic.task import PendingTaskStep

    pending = PendingTaskStep(workflow_name="wf", state_name="ask", task_id="t1")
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
        assert payload["task"]["state_name"] == "done"
        assert payload["task"]["maybe_previous"]["message"] == "yes"


def test_handle_reply_explicit_transition():
    from smagentic.actions import PendingAction
    from smagentic.cli import handle_reply
    from smagentic.task import PendingTaskStep

    pending = PendingTaskStep(workflow_name="wf", state_name="ask", task_id="t1")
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
        assert payload["task"]["state_name"] == "yes"


def test_handle_reply_bad_transition_exits():
    from smagentic.actions import PendingAction
    from smagentic.cli import handle_reply
    from smagentic.task import PendingTaskStep

    pending = PendingTaskStep(workflow_name="wf", state_name="ask", task_id="t1")
    action = PendingAction(task=pending, prompt="What?", transitions=["yes", "no"])

    get_resp = MagicMock()
    get_resp.json.return_value = action.model_dump()

    with patch("niquests.get", return_value=get_resp), pytest.raises(SystemExit):
        handle_reply(_make_args(task_id="t1", message="go", transition="maybe"))


def test_handle_host_calls_uvicorn(tmp_path):
    from smagentic.cli import handle_host

    cfg = tmp_path / "cfg.yaml"
    cfg.write_text("workflows: {}\n")

    with patch("uvicorn.run") as mock_run, patch("smagentic.cli.create_app") as mock_create:
        mock_create.return_value = MagicMock()
        handle_host(_make_args(configs=[cfg], host="127.0.0.1", port=8000, db_path=None))
        mock_create.assert_called_once_with([cfg], db_path=None)
        mock_run.assert_called_once()
        assert mock_run.call_args[1]["host"] == "127.0.0.1"
        assert mock_run.call_args[1]["port"] == 8000


def test_handle_reply_not_pending_exits():
    from smagentic.actions import StopAction
    from smagentic.cli import handle_reply
    from smagentic.task import FinalizedTaskStep

    finalized = FinalizedTaskStep(
        workflow_name="wf", state_name="done", task_id="t1", message="done"
    )
    action = StopAction(task=finalized)

    get_resp = MagicMock()
    get_resp.json.return_value = action.model_dump()

    with patch("niquests.get", return_value=get_resp), pytest.raises(SystemExit):
        handle_reply(_make_args(task_id="t1", message="hi", transition="done"))

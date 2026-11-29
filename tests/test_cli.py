import argparse
import json
from typing import Any
from unittest.mock import MagicMock, patch

import pytest

from smagentic import cli
from smagentic.actions import NextAction, PendingAction, StopAction
from smagentic.task import Revision, Task

URL = "http://localhost:8000"


def _args(**kwargs: Any) -> argparse.Namespace:
    defaults: dict[str, Any] = {"url": URL, "follow": False, "interval": 0.0}
    return argparse.Namespace(**{**defaults, **kwargs})


def _resp(body: Any, status: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.ok = status < 400
    resp.status_code = status
    resp.json.return_value = body
    resp.text = json.dumps(body)
    return resp


def _json(action: Any) -> dict:
    return json.loads(action.model_dump_json())


def _pending_task():
    task = Task.create("wf", "add hello").map_step(lambda s: s.next_step("implement"))
    revision = Revision(source="fake-1", name="feat", id="a" * 40)
    return task.with_step(task.step.finalize("implemented", produced=revision).next_step("approve"))


def _pending_action(transitions=("land", "implement")) -> PendingAction:
    return PendingAction(task=_pending_task(), prompt="Land it?", transitions=list(transitions))


def test_url_default(monkeypatch):
    monkeypatch.delenv("SMAGENTIC_URL", raising=False)
    assert cli._make_client_parser().parse_args([]).url == URL


def test_url_from_env(monkeypatch):
    monkeypatch.setenv("SMAGENTIC_URL", "http://myserver:9000")
    assert cli._make_client_parser().parse_args([]).url == "http://myserver:9000"


def test_url_flag_overrides_env(monkeypatch):
    monkeypatch.setenv("SMAGENTIC_URL", "http://myserver:9000")
    args = cli._make_client_parser().parse_args(["--url", "http://other:1234"])
    assert args.url == "http://other:1234"


def test_parser_has_the_commands():
    parser = cli.build_parser()
    args = parser.parse_args(["run", "wf", "msg", "--context", "a=b", "--follow"])
    assert (args.workflow, args.message, args.context, args.follow) == (
        "wf",
        "msg",
        [("a", "b")],
        True,
    )
    args = parser.parse_args(["reply", "t1", "ok", "--transition", "land"])
    assert (args.task_id, args.message, args.transition) == ("t1", "ok", "land")
    assert parser.parse_args(["nodes", "t1"]).func is cli.handle_nodes
    args = parser.parse_args(["host", "a.yaml", "--port", "9000", "--db-path", "x.db"])
    assert args.port == 9000 and str(args.db_path) == "x.db"
    assert args.workers == 1
    assert parser.parse_args(["host", "a.yaml", "--workers", "4"]).workers == 4
    assert parser.parse_args(["cancel", "t1"]).func is cli.handle_cancel
    assert parser.parse_args(["release", "t1"]).func is cli.handle_release


def test_cancel_posts_to_the_task():
    with patch("niquests.post", return_value=_resp({"task_id": "t"})) as mock_post:
        cli.handle_cancel(_args(task_id="t"))
    assert mock_post.call_args[0][0] == f"{URL}/tasks/t/cancel"


def test_release_deletes_the_tasks_nodes():
    with patch("niquests.delete", return_value=_resp({"task_id": "t"})) as mock_delete:
        cli.handle_release(_args(task_id="t"))
    assert mock_delete.call_args[0][0] == f"{URL}/tasks/t/nodes"


@pytest.mark.parametrize(
    ("handler", "kwargs", "endpoint", "body"),
    [
        (cli.handle_workflows, {}, "/workflows", [{"name": "wf1", "description": "d"}]),
        (cli.handle_workflow, {"name": "wf1"}, "/workflows/wf1", {"name": "wf1"}),
        (
            cli.handle_tasks,
            {},
            "/tasks",
            [
                {
                    "task_id": "abc",
                    "workflow_name": "wf1",
                    "status": "running",
                    "state_name": "implement",
                    "parent_task_id": None,
                }
            ],
        ),
        (cli.handle_task, {"task_id": "abc"}, "/tasks/abc", {"type": "stop"}),
        (cli.handle_nodes, {"task_id": "abc"}, "/tasks/abc/nodes", []),
    ],
)
def test_get_handlers_call_endpoint(handler, kwargs, endpoint, body):
    with patch("niquests.get", return_value=_resp(body)) as mock_get:
        handler(_args(**kwargs))
    mock_get.assert_called_once_with(URL + endpoint)


def test_nodes_lists_records(capsys):
    record = {
        "task_id": "t",
        "environment": "work",
        "role": "implement",
        "instance": "fake-1",
        "harness": "pi",
        "workdir": "/w",
    }
    with patch("niquests.get", return_value=_resp([record])):
        cli.handle_nodes(_args(task_id="t"))
    out = capsys.readouterr().out
    assert "fake-1" in out and "implement" in out and "pi" in out
    assert "devbox attach" in out


def test_error_response_exits_with_detail(capsys):
    with (
        patch("niquests.get", return_value=_resp({"detail": "Task 'x' not found"}, 404)),
        pytest.raises(SystemExit) as exc,
    ):
        cli.handle_task(_args(task_id="x"))
    assert exc.value.code == 1
    assert "404: Task 'x' not found" in capsys.readouterr().err


def test_parse_kv():
    assert cli._parse_kv("foo=bar") == ("foo", "bar")
    assert cli._parse_kv("url=http://x=y") == ("url", "http://x=y")
    with pytest.raises(argparse.ArgumentTypeError):
        cli._parse_kv("noequals")


def test_run_posts_initial_task_step():
    with patch("niquests.post", return_value=_resp({"task_id": "abc123"})) as mock_post:
        cli.handle_run(_args(workflow="my-wf", message="hello", context=[("key", "val")]))
    assert mock_post.call_args[0][0] == f"{URL}/tasks"
    payload = json.loads(mock_post.call_args[1]["data"])
    assert payload["overwrite"] is False
    assert payload["task"]["step"]["type"] == "initial"
    assert payload["task"]["workflow_name"] == "my-wf"
    assert payload["task"]["step"]["message"] == "hello"
    assert payload["task"]["context"] == {"key": "val"}


def test_run_follow_prints_steps_until_pending(capsys):
    pending = _pending_action()
    # The same task, earlier: at its first step.
    first = pending.task.step.previous.maybe_previous
    assert first is not None
    running = NextAction(task=pending.task.with_step(first.next_step("implement")))
    responses = [_resp(_json(running)), _resp(_json(running)), _resp(_json(pending))]
    with (
        patch("niquests.post", return_value=_resp({"task_id": pending.task.task_id})),
        patch("niquests.get", side_effect=responses),
    ):
        cli.handle_run(_args(workflow="wf", message="add hello", context=[], follow=True))
    out = capsys.readouterr().out
    assert out.count("task add hello") == 1
    assert out.count("… implement") == 1
    assert "implement implemented → feat @ aaaaaaaaaaaa" in out
    assert "Waiting: Land it?" in out
    assert "Transitions: land, implement" in out


def test_follow_exits_nonzero_on_error(capsys):
    task = Task.create("wf", "go").map_step(lambda s: s.next_step("implement"))
    try:
        raise RuntimeError("agent did not transition")
    except RuntimeError as exc:
        failed = task.step.finalize("agent did not transition", exception=exc)
    stop = StopAction(task=task.with_step(failed))
    with (
        patch("niquests.post", return_value=_resp({"task_id": task.task_id})),
        patch("niquests.get", return_value=_resp(_json(stop))),
        pytest.raises(SystemExit) as exc_info,
    ):
        cli.handle_run(_args(workflow="wf", message="go", context=[], follow=True))
    assert exc_info.value.code == 1
    out = capsys.readouterr().out
    assert "agent did not transition" in out
    assert "error" in out


def test_reply_posts_transition_and_message():
    pending = _pending_action()
    with (
        patch("niquests.get", return_value=_resp(_json(pending))),
        patch("niquests.post", return_value=_resp({"task_id": "t"})) as mock_post,
    ):
        cli.handle_reply(_args(task_id="t", message="ship it", transition="land"))
    assert mock_post.call_args[0][0] == f"{URL}/tasks/t/reply"
    assert json.loads(mock_post.call_args[1]["data"]) == {
        "transition": "land",
        "message": "ship it",
    }


def test_reply_interactive(monkeypatch):
    pending = _pending_action()
    answers = iter(["looks good", "1"])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))
    with (
        patch("niquests.get", return_value=_resp(_json(pending))),
        patch("niquests.post", return_value=_resp({"task_id": "t"})) as mock_post,
    ):
        cli.handle_reply(_args(task_id="t", message=None, transition=None))
    body = json.loads(mock_post.call_args[1]["data"])
    assert body == {"transition": "land", "message": "looks good"}


def test_reply_single_transition_is_auto_selected():
    pending = _pending_action(transitions=("land",))
    with (
        patch("niquests.get", return_value=_resp(_json(pending))),
        patch("niquests.post", return_value=_resp({"task_id": "t"})) as mock_post,
    ):
        cli.handle_reply(_args(task_id="t", message="ok", transition=None))
    assert json.loads(mock_post.call_args[1]["data"])["transition"] == "land"


def test_reply_rejects_unknown_transition(capsys):
    with (
        patch("niquests.get", return_value=_resp(_json(_pending_action()))),
        pytest.raises(SystemExit),
    ):
        cli.handle_reply(_args(task_id="t", message="x", transition="nope"))
    assert "Unknown transition 'nope'" in capsys.readouterr().err


def test_reply_to_task_not_pending_fails(capsys):
    task = Task.create("wf", "go").map_step(lambda s: s.next_step("implement"))
    with (
        patch("niquests.get", return_value=_resp(_json(NextAction(task=task)))),
        pytest.raises(SystemExit),
    ):
        cli.handle_reply(_args(task_id="t", message="x", transition=None))
    assert "not waiting for a reply (running)" in capsys.readouterr().err

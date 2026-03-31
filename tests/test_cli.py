from unittest.mock import MagicMock, patch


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

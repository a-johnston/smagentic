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

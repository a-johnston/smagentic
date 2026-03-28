
import pytest

from smagentic.server.app import create_app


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

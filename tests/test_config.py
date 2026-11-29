from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel

from smagentic.actions import Action
from smagentic.config import Config
from smagentic.environments import Environment
from smagentic.task import InitialTaskStep, PendingTaskStep, Task


class StubEnvironment(Environment, key="stub"):
    async def acquire(self, key, harness):
        raise NotImplementedError

    async def is_alive(self, record):
        raise NotImplementedError

    def acp_command(self, record):
        raise NotImplementedError

    async def host_address(self):
        raise NotImplementedError

    async def is_clean(self, record):
        raise NotImplementedError

    async def resolve(self, record, branch):
        raise NotImplementedError

    async def export(self, record, branch):
        raise NotImplementedError

    async def import_revision(self, record, revision):
        raise NotImplementedError

    async def land(self, revision, onto):
        raise NotImplementedError

    async def release(self, record):
        raise NotImplementedError

    async def base(self):
        raise NotImplementedError


class StubState(BaseModel):
    agent: str | None = None
    environment: str | None = None
    role: str | None = None


# Replaced by StateMachineWorkflow once it exists (Task 8).
from smagentic.workflows import Workflow  # noqa: E402


class StubWorkflow(Workflow, key="stub"):
    states: dict[str, StubState]

    def process_initial_step(self, step: InitialTaskStep) -> PendingTaskStep:
        return step.next_step(next(iter(self.states)))

    async def process_step(self, task: Task[PendingTaskStep]) -> Action:
        raise NotImplementedError


def _write(path: Path, data: dict) -> Path:
    path.write_text(yaml.safe_dump(data))
    return path


def _config(tmp_path: Path, **overrides) -> dict:
    data = {
        "agents": {
            "implementer": {"harness": "pi", "model": "m1", "effort": "high"},
            "reviewer": {"harness": "claude"},
        },
        "environments": {"stub:work": {"project": str(tmp_path / "project")}},
        "workflows": {
            "stub:flow": {
                "states": {
                    "implement": {"agent": "implementer", "environment": "work"},
                    "review": {"agent": "reviewer", "environment": "work"},
                    "done": {},
                }
            }
        },
    }
    data.update(overrides)
    return data


def test_load(tmp_path):
    config = Config.load(_write(tmp_path / "c.yaml", _config(tmp_path)))
    assert set(config.agents) == {"implementer", "reviewer"}
    assert config.agents["implementer"].name == "implementer"
    assert config.agents["implementer"].model == "m1"
    assert config.agents["reviewer"].harness == "claude"
    env = config.environments["work"]
    assert isinstance(env, StubEnvironment)
    assert env.name == "work"
    assert env.project == tmp_path / "project"
    assert isinstance(config.workflows["flow"], StubWorkflow)


def test_project_expands_user(tmp_path):
    data = _config(tmp_path, environments={"stub:work": {"project": "~/code/x"}})
    config = Config.load(_write(tmp_path / "c.yaml", data))
    assert config.environments["work"].project == Path("~/code/x").expanduser()


def test_includes_merge(tmp_path):
    data = _config(tmp_path)
    agents = data.pop("agents")
    _write(tmp_path / "agents.yaml", {"agents": agents})
    data["include"] = ["agents.yaml"]
    data["agents"] = {"reviewer": {"harness": "claude", "model": "opus"}}
    config = Config.load(_write(tmp_path / "c.yaml", data))
    assert config.agents["implementer"].harness == "pi"
    assert config.agents["reviewer"].model == "opus"


def _flow(**states) -> dict:
    return {"stub:flow": {"states": states}}


@pytest.mark.parametrize(
    ("workflows", "environments", "message"),
    [
        (_flow(a={"agent": "nobody", "environment": "work"}), None, "unknown agent"),
        (_flow(a={"agent": "implementer", "environment": "nowhere"}), None, "unknown environment"),
        (
            _flow(
                a={"agent": "implementer", "environment": "work", "role": "x"},
                b={"agent": "reviewer", "environment": "work", "role": "x"},
            ),
            None,
            "role 'x' is shared by states with different agents",
        ),
        (
            _flow(
                a={"agent": "implementer", "environment": "work", "role": "x"},
                b={"agent": "implementer", "environment": "other", "role": "x"},
            ),
            {"stub:work": {"project": "/p"}, "stub:other": {"project": "/p"}},
            "role 'x' is shared by states with different agents or environments",
        ),
        (
            _flow(a={"agent": "implementer", "environment": "work"}),
            {"stub:work": {"project": "/p1"}, "stub:other": {"project": "/p2"}},
            "one project per config",
        ),
    ],
)
def test_validate_references_errors(tmp_path, workflows, environments, message):
    data = _config(tmp_path, workflows=workflows)
    if environments:
        data["environments"] = environments
    with pytest.raises(ValueError, match=message):
        Config.load(_write(tmp_path / "c.yaml", data))


def test_shared_role_with_same_agent_is_fine(tmp_path):
    flow = _flow(
        a={"agent": "implementer", "environment": "work", "role": "x"},
        b={"agent": "implementer", "environment": "work", "role": "x"},
    )
    Config.load(_write(tmp_path / "c.yaml", _config(tmp_path, workflows=flow)))

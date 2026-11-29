import json
import sys
from pathlib import Path
from typing import Any

import pytest

from smagentic.environments import ContainerKey, Environment, EnvironmentError
from smagentic.environments.devbox import DevboxEnvironment
from smagentic.store import ContainerRecord
from smagentic.task import Revision
from tests.fakes.git import git, init_repo

FAKE_DEVBOX = Path(__file__).parent / "fake_devbox.py"
FEAT = "f339e1cf0bdd075d42b6bbf98dbe10a8fd6cf7c8"


class Devbox:
    """The fake devbox's state directory: what it was called with, and what it answers."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.executable = path / "devbox"
        self.executable.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_DEVBOX}" "$@"\n')
        self.executable.chmod(0o755)
        self._responses: dict[str, Any] = {}

    def respond(self, key: str, stdout: str = "", stderr: str = "", exit: int = 0) -> None:
        self._responses[key] = {"stdout": stdout, "stderr": stderr, "exit": exit}
        (self.path / "responses.json").write_text(json.dumps(self._responses))

    @property
    def calls(self) -> list[list[str]]:
        log = self.path / "argv.jsonl"
        if not log.exists():
            return []
        return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.fixture
def devbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Devbox:
    state = tmp_path / "devbox"
    state.mkdir()
    monkeypatch.setenv("FAKE_DEVBOX_DIR", str(state))
    return Devbox(state)


@pytest.fixture
def project(tmp_path: Path) -> Path:
    return init_repo(tmp_path / "project")


def make_env(devbox: Devbox, project: Path, **extra: Any) -> DevboxEnvironment:
    return DevboxEnvironment.model_validate(
        {"name": "work", "project": str(project), "executable": str(devbox.executable), **extra}
    )


@pytest.fixture
def env(devbox: Devbox, project: Path) -> DevboxEnvironment:
    return make_env(devbox, project)


RECORD = ContainerRecord(
    task_id="t1",
    environment="work",
    role="implement",
    instance="devbox-purple",
    harness="claude",
    workdir="/workspace/devbox-rec",
)


def test_config_discriminator_is_devbox(project: Path):
    env = Environment.model_validate({"type": "devbox", "name": "w", "project": str(project)})
    assert isinstance(env, DevboxEnvironment)
    assert env.executable == "devbox"


async def test_acquire(env: DevboxEnvironment, devbox: Devbox, project: Path):
    record = await env.acquire(ContainerKey("t1", "work", "implement"), "claude")
    assert devbox.calls == [
        ["new", "claude", "--no-launch", "--project", str(project), "--json"],
    ]
    assert record == RECORD


async def test_acquire_passes_options(devbox: Devbox, project: Path):
    env = make_env(devbox, project, allow_root=True, no_config=True, preset="py")
    await env.acquire(ContainerKey("t1", "work", "implement"), "pi")
    assert devbox.calls == [
        [
            "new",
            "pi",
            "--no-launch",
            "--project",
            str(project),
            "--allow-root",
            "--no-config",
            "--environment",
            "py",
            "--json",
        ]
    ]


async def test_is_alive(env: DevboxEnvironment, devbox: Devbox):
    assert await env.is_alive(RECORD)
    assert not await env.is_alive(RECORD.model_copy(update={"instance": "devbox-gone"}))
    stopped = [{"id": "devbox-purple", "state": "stopped"}]
    devbox.respond("ls", stdout=json.dumps(stopped))
    assert not await env.is_alive(RECORD)
    assert devbox.calls[0] == ["ls", "--json"]


def test_acp_command(env: DevboxEnvironment, devbox: Devbox):
    assert env.acp_command(RECORD) == [str(devbox.executable), "acp", "devbox-purple"]


async def test_host_address_is_cached(env: DevboxEnvironment, devbox: Devbox):
    assert await env.host_address() == "192.168.64.1"
    assert await env.host_address() == "192.168.64.1"
    assert devbox.calls == [["host-address", "--json"]]


async def test_is_clean(env: DevboxEnvironment, devbox: Devbox):
    assert await env.is_clean(RECORD)
    assert devbox.calls == [["exec", "devbox-purple", "--", "git", "status", "--porcelain"]]
    devbox.respond("exec git status --porcelain", stdout="?? dirt\n")
    assert not await env.is_clean(RECORD)


async def test_resolve(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond("exec git rev-parse --verify feat^{commit}", stdout=FEAT + "\n")
    assert await env.resolve(RECORD, "feat") == FEAT
    assert devbox.calls == [
        ["exec", "devbox-purple", "--", "git", "rev-parse", "--verify", "feat^{commit}"]
    ]


async def test_resolve_missing_branch_raises(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond(
        "exec git rev-parse --verify nope^{commit}",
        stderr="fatal: Needed a single revision\n",
        exit=128,
    )
    with pytest.raises(EnvironmentError, match="nope"):
        await env.resolve(RECORD, "nope")


def verify(branch: str) -> str:
    return f"exec git rev-parse --verify {branch}^{{commit}}"


async def test_export_names_the_commit_in_the_container(env: DevboxEnvironment, devbox: Devbox):
    # Nothing is copied to the host: the next node imports it from this container's clone.
    devbox.respond(verify("refs/heads/feat"), stdout=FEAT + "\n")
    revision = await env.export(RECORD, "feat")
    assert devbox.calls == [
        ["exec", "devbox-purple", "--", "git", "rev-parse", "--verify", "refs/heads/feat^{commit}"]
    ]
    assert revision == Revision(source="devbox-purple", name="feat", id=FEAT)


async def test_export_of_unknown_branch_raises(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond(verify("refs/heads/nope"), stderr="fatal: Needed a single revision\n", exit=128)
    with pytest.raises(EnvironmentError, match="no branch 'nope'"):
        await env.export(RECORD, "nope")


@pytest.mark.parametrize("name", ["HEAD", "-b", "feat~1", "a b", ""])
async def test_export_refuses_what_is_not_a_branch_name(
    env: DevboxEnvironment, devbox: Devbox, name: str
):
    # Only a local branch can be handed off: a later `devbox sync -b` or `land` names it.
    with pytest.raises(EnvironmentError, match="not a branch name"):
        await env.export(RECORD, name)
    assert devbox.calls == []


async def test_import_from_another_container(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond(verify("host/pink/feat"), stdout=FEAT + "\n")
    revision = Revision(source="devbox-pink", name="feat", id=FEAT)
    assert await env.import_revision(RECORD, revision) == "host/pink/feat"
    assert devbox.calls == [
        ["sync", "devbox-purple", "--from", "devbox-pink", "-b", "feat"],
        ["exec", "devbox-purple", "--", "git", "rev-parse", "--verify", "host/pink/feat^{commit}"],
    ]


async def test_import_pins_the_handed_off_commit(env: DevboxEnvironment, devbox: Devbox):
    # The source kept committing after handing the branch off: deliver what was handed off.
    devbox.respond(verify("host/pink/feat"), stdout="f" * 40 + "\n")
    revision = Revision(source="devbox-pink", name="feat", id=FEAT)
    assert await env.import_revision(RECORD, revision) == "host/pink/feat"
    assert devbox.calls[-1] == [
        "exec",
        "devbox-purple",
        "--",
        "git",
        "update-ref",
        "refs/remotes/host/pink/feat",
        FEAT,
    ]


async def test_import_of_a_vanished_commit_raises(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond(verify("host/pink/feat"), stdout="f" * 40 + "\n")
    devbox.respond(
        f"exec git update-ref refs/remotes/host/pink/feat {FEAT}",
        stderr="fatal: update_ref failed\n",
        exit=128,
    )
    with pytest.raises(EnvironmentError, match=f"{FEAT[:12]}.*devbox-pink"):
        await env.import_revision(RECORD, Revision(source="devbox-pink", name="feat", id=FEAT))


async def test_import_from_the_host(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond(verify("host/main"), stdout=FEAT + "\n")
    revision = Revision(source="host", name="main", id=FEAT)
    assert await env.import_revision(RECORD, revision) == "host/main"
    assert devbox.calls[0] == ["sync", "devbox-purple", "-b", "main"]


async def test_land(env: DevboxEnvironment, devbox: Devbox):
    revision = Revision(source="devbox-purple", name="feat", id=FEAT)
    assert await env.land(revision, onto="main") == FEAT
    assert devbox.calls == [
        ["land", "devbox-purple", "feat", "--no-sync", "--onto", "main", "--expect", FEAT, "--json"]
    ]


async def test_land_of_a_host_revision_raises(env: DevboxEnvironment, devbox: Devbox):
    with pytest.raises(EnvironmentError, match="already on the host"):
        await env.land(Revision(source="host", name="main", id=FEAT), onto="main")
    assert devbox.calls == []


async def test_land_refusal_raises_with_stderr(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond("land", stderr="devbox: Cannot land in /p: check out other first\n", exit=1)
    revision = Revision(source="devbox-purple", name="feat", id=FEAT)
    with pytest.raises(EnvironmentError) as excinfo:
        await env.land(revision, onto="other")
    assert str(excinfo.value) == "devbox: Cannot land in /p: check out other first"


async def test_release(env: DevboxEnvironment, devbox: Devbox):
    await env.release(RECORD)
    assert devbox.calls == [["rm", "devbox-purple"]]


async def test_base_reads_the_host_checkout(env: DevboxEnvironment, devbox: Devbox, project: Path):
    git(project, "checkout", "-q", "-b", "trunk")
    head = git(project, "rev-parse", "HEAD")
    assert await env.base() == Revision(source="host", name="trunk", id=head)
    assert devbox.calls == []


async def test_nonzero_exit_raises_stderr(env: DevboxEnvironment, devbox: Devbox):
    devbox.respond("new", stderr="devbox: container system is not running\n", exit=1)
    with pytest.raises(EnvironmentError, match="^devbox: container system is not running$"):
        await env.acquire(ContainerKey("t1", "work", "implement"), "claude")


async def test_missing_executable_raises(project: Path, tmp_path: Path):
    env = DevboxEnvironment.model_validate(
        {"name": "w", "project": str(project), "executable": str(tmp_path / "no-devbox")}
    )
    with pytest.raises(EnvironmentError, match="no-devbox"):
        await env.host_address()

from pathlib import Path

import pytest

from smagentic.environments import ContainerKey, EnvironmentError
from tests.fakes.environment import FakeEnvironment
from tests.fakes.git import commit_file, git


def _key(role: str = "implement") -> ContainerKey:
    return ContainerKey("task-1", "work", role)


async def test_round_trip(fake_env: FakeEnvironment, project: Path):
    base = await fake_env.base()
    assert (base.source, base.name, base.host) == ("host", "main", "main")
    assert base.id == git(project, "rev-parse", "HEAD")

    first = await fake_env.acquire(_key(), "pi")
    assert first.instance == "fake-1"
    assert first.harness == "pi"
    assert await fake_env.is_alive(first)
    clone = Path(first.workdir)
    git(clone, "checkout", "-q", "-b", "feat")
    commit = commit_file(clone, "hello.py", "def hello(): return 'hello'\n")
    assert await fake_env.is_clean(first)
    assert await fake_env.resolve(first, "feat") == commit

    revision = await fake_env.export(first, "feat")
    assert (revision.source, revision.name, revision.id) == ("fake-1", "feat", commit)
    assert revision.host == "fake-1/feat"
    assert git(project, "rev-parse", "fake-1/feat") == commit

    second = await fake_env.acquire(_key("review"), "claude")
    assert second.instance == "fake-2"
    name = await fake_env.import_revision(second, revision)
    assert name == "host/fake-1/feat"
    assert await fake_env.resolve(second, name) == commit

    landed = await fake_env.land(revision, "main")
    assert git(project, "rev-parse", "main") == landed
    assert (project / "hello.py").exists()
    assert git(project, "status", "--porcelain") == ""

    await fake_env.release(first)
    assert not await fake_env.is_alive(first)


async def test_is_clean_false_with_uncommitted_file(fake_env: FakeEnvironment):
    record = await fake_env.acquire(_key(), "pi")
    (Path(record.workdir) / "scratch.txt").write_text("wip")
    assert not await fake_env.is_clean(record)


async def test_resolve_missing_branch_raises(fake_env: FakeEnvironment):
    record = await fake_env.acquire(_key(), "pi")
    with pytest.raises(EnvironmentError, match="no branch 'nope'"):
        await fake_env.resolve(record, "nope")


async def test_land_refuses_other_branch(fake_env: FakeEnvironment, project: Path):
    record = await fake_env.acquire(_key(), "pi")
    git(Path(record.workdir), "checkout", "-q", "-b", "feat")
    commit_file(Path(record.workdir), "a.txt", "a\n")
    revision = await fake_env.export(record, "feat")
    git(project, "checkout", "-q", "-b", "elsewhere")
    with pytest.raises(EnvironmentError, match="not 'main'"):
        await fake_env.land(revision, "main")


async def test_land_refuses_dirty_host(fake_env: FakeEnvironment, project: Path):
    record = await fake_env.acquire(_key(), "pi")
    git(Path(record.workdir), "checkout", "-q", "-b", "feat")
    commit_file(Path(record.workdir), "a.txt", "a\n")
    revision = await fake_env.export(record, "feat")
    (project / "README.md").write_text("dirty\n")
    with pytest.raises(EnvironmentError, match="uncommitted"):
        await fake_env.land(revision, "main")


async def test_land_rebases_onto_moved_base(fake_env: FakeEnvironment, project: Path):
    record = await fake_env.acquire(_key(), "pi")
    git(Path(record.workdir), "checkout", "-q", "-b", "feat")
    commit_file(Path(record.workdir), "a.txt", "a\n")
    revision = await fake_env.export(record, "feat")
    moved = commit_file(project, "b.txt", "b\n")
    landed = await fake_env.land(revision, "main")
    assert git(project, "rev-parse", "HEAD~1") == moved
    assert git(project, "rev-parse", "HEAD") == landed
    assert (project / "a.txt").exists() and (project / "b.txt").exists()


async def test_conflicting_land_leaves_project_clean(fake_env: FakeEnvironment, project: Path):
    record = await fake_env.acquire(_key(), "pi")
    git(Path(record.workdir), "checkout", "-q", "-b", "feat")
    commit_file(Path(record.workdir), "README.md", "theirs\n")
    revision = await fake_env.export(record, "feat")
    before = commit_file(project, "README.md", "ours\n")
    with pytest.raises(EnvironmentError, match="does not rebase cleanly"):
        await fake_env.land(revision, "main")
    assert git(project, "status", "--porcelain") == ""
    assert git(project, "rev-parse", "HEAD") == before
    assert git(project, "symbolic-ref", "--short", "HEAD") == "main"
    assert git(project, "worktree", "list").count("\n") == 0

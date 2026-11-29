from pathlib import Path
from typing import Any, cast

import jsonschema
import pytest
from pydantic import ValidationError

from smagentic.environments import ContainerKey, EnvironmentError
from smagentic.nodes import Node
from smagentic.task import Revision
from smagentic.workflows.fsm.control import TransitionCall, make_spawn_tool, make_transition_tool
from tests.fakes.environment import FakeEnvironment
from tests.fakes.git import commit_file, git


async def _node(fake_env: FakeEnvironment, role: str = "implement") -> Node:
    record = await fake_env.acquire(ContainerKey("t", "work", role), "pi")
    return Node(
        key=ContainerKey("t", "work", role),
        record=record,
        environment=fake_env,
        session=cast(Any, None),
        tools=cast(Any, None),
        new_conversation=True,
    )


class ExportSpy:
    def __init__(self, env: FakeEnvironment) -> None:
        self.calls: list[str] = []
        self._export = env.export
        object.__setattr__(env, "export", self)

    async def __call__(self, record, branch):
        self.calls.append(branch)
        return await self._export(record, branch)


def test_schema_lists_state_names(tmp_path):
    tool = make_transition_tool(["review", "done"], cast(Any, None), None, None)
    assert tool.exits
    assert tool.parameters["properties"]["to_state"]["enum"] == ["review", "done"]
    assert tool.parameters["required"] == ["to_state", "branch", "message"]
    jsonschema.validate({"to_state": "done", "branch": "b", "message": "m"}, tool.parameters)


async def test_clean_committed_branch_transitions_and_exports(fake_env, project):
    node = await _node(fake_env)
    workdir = Path(node.record.workdir)
    git(workdir, "checkout", "-q", "-b", "feat")
    commit = commit_file(workdir, "hello.py", "x = 1\n")
    tool = make_transition_tool(["review"], node, None, None)
    call = await tool.handler(to_state="review", branch="feat", message="did it")
    assert isinstance(call, TransitionCall)
    assert call.to_state == "review"
    assert call.message == "did it"
    assert call.produced.id == commit
    assert call.produced.host == f"{node.record.instance}/feat"
    assert git(project, "rev-parse", call.produced.host) == commit
    assert "review" in str(call)


async def test_dirty_tree_errors(fake_env):
    node = await _node(fake_env)
    (Path(node.record.workdir) / "wip.txt").write_text("wip")
    tool = make_transition_tool(["review"], node, None, None)
    with pytest.raises(ValueError, match="uncommitted"):
        await tool.handler(to_state="review", branch="main", message="m")


async def test_missing_branch_errors(fake_env):
    node = await _node(fake_env)
    tool = make_transition_tool(["review"], node, None, None)
    with pytest.raises(EnvironmentError, match="no branch 'nope'"):
        await tool.handler(to_state="review", branch="nope", message="m")


async def test_unknown_state_errors(fake_env):
    node = await _node(fake_env)
    tool = make_transition_tool(["review"], node, None, None)
    with pytest.raises(ValidationError):
        await tool.handler(to_state="done", branch="main", message="m")


async def test_unchanged_start_is_not_exported(fake_env):
    # The implementer's branch, already exported and imported into the reviewer's container.
    implementer = await _node(fake_env)
    git(Path(implementer.record.workdir), "checkout", "-q", "-b", "feat")
    commit_file(Path(implementer.record.workdir), "a.txt", "a\n")
    start: Revision = await fake_env.export(implementer.record, "feat")
    reviewer = await _node(fake_env, "review")
    start_name = await fake_env.import_revision(reviewer.record, start)

    spy = ExportSpy(fake_env)
    tool = make_transition_tool(["approve"], reviewer, start, start_name)
    call = await tool.handler(to_state="approve", branch=start_name, message="lgtm")
    assert call.produced == start
    assert spy.calls == []


async def test_changed_start_branch_is_exported(fake_env):
    node = await _node(fake_env)
    base = await fake_env.base()
    commit_file(Path(node.record.workdir), "a.txt", "a\n")  # on main, past the base
    spy = ExportSpy(fake_env)
    tool = make_transition_tool(["review"], node, base, "main")
    call = await tool.handler(to_state="review", branch="main", message="m")
    assert spy.calls == ["main"]
    assert call.produced != base


async def test_second_call_errors(fake_env):
    node = await _node(fake_env)
    tool = make_transition_tool(["review", "done"], node, None, None)
    first = await tool.handler(to_state="review", branch="main", message="m")
    with pytest.raises(ValueError, match="already transitioned to 'review'"):
        await tool.handler(to_state="done", branch="main", message="m2")
    assert first.to_state == "review"


async def test_spawn_tool_passes_arguments():
    calls: list[tuple] = []

    async def spawn(workflow_name: str, message: str, branch: str | None) -> str:
        calls.append((workflow_name, message, branch))
        return "spawned task-9"

    tool = make_spawn_tool(spawn)
    assert not tool.exits
    assert tool.parameters["required"] == ["workflow_name", "message"]
    assert await tool.handler(workflow_name="child", message="go") == "spawned task-9"
    await tool.handler(workflow_name="child", message="go", branch="feat")
    assert calls == [("child", "go", None), ("child", "go", "feat")]

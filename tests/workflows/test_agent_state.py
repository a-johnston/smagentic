"""End-to-end agent node tests: a real Runner and Nodes, the git-backed fake environment and the
scripted fake ACP agent."""

import asyncio
from pathlib import Path
from typing import Any

import pytest

from smagentic.actions import Action, PendingAction, StopAction
from smagentic.agents import AgentSpec
from smagentic.context import AppContext
from smagentic.nodes import Nodes
from smagentic.store import MemoryTaskStore
from smagentic.task import FinalizedTaskStep, TaskStep
from smagentic.workflows.fsm import AgentState, StateMachineWorkflow
from smagentic.workflows.fsm.agent_state import HINT
from tests.fakes.environment import FakeEnvironment
from tests.fakes.git import git
from tests.fakes.scripts import events, write_script

AGENTS = {
    "implementer": AgentSpec(name="implementer", harness="pi", model="m2", effort="high"),
    "reviewer": AgentSpec(name="reviewer", harness="claude"),
}

COMMIT_HELLO = (
    "git checkout -q -B feat && printf 'def hello():\\n    return \"hello\"\\n' > hello.py"
    " && git add hello.py && git commit -qm 'Add hello'"
)
COMMIT_DOCSTRING = "printf '\\n# says hello\\n' >> hello.py && git commit -qam 'Document hello'"


def transition(to_state: str, branch: str = "$START", message: str = "") -> dict[str, Any]:
    args = {"to_state": to_state, "branch": branch, "message": message or f"to {to_state}"}
    return {"call": "transition", "args": args}


def workflow(
    states: dict[str, Any], name: str = "flow", initial: str = "implement"
) -> StateMachineWorkflow:
    return StateMachineWorkflow.model_validate(
        {"name": name, "initial_state": initial, "states": states}
    )


def agent_state(agent: str, transitions: list[str], **extra: Any) -> dict[str, Any]:
    return {"agent": agent, "environment": "work", "transitions": transitions, **extra}


IMPLEMENT_REVIEW: dict[str, Any] = {
    "agent:implement": agent_state("implementer", ["review"], prompt="Implement it."),
    "agent:review": agent_state("reviewer", ["implement", "done"], prompt="Review it."),
    "terminal:done": {},
}


class Harness:
    def __init__(self, tmp_path: Path, env: FakeEnvironment) -> None:
        self.tmp_path = tmp_path
        self.env = env
        self.store = MemoryTaskStore()
        self.scripts: dict[str, Path] = {}

    def script(self, role: str, *turns: list[dict[str, Any]]) -> Path:
        path = write_script(self.tmp_path / "scripts" / f"{role}.json", list(turns))
        self.scripts[role] = path
        self.env.scripts = {r: str(p) for r, p in self.scripts.items()}
        return path

    async def run(
        self,
        *workflows: StateMachineWorkflow,
        message: str = "Add hello()",
        agents: dict[str, AgentSpec] = AGENTS,
    ) -> Action:
        nodes = Nodes(self.store, {"work": self.env})
        app = AppContext.create(
            *workflows,
            store=self.store,
            agents=agents,
            environments={"work": self.env},
            nodes=nodes,
        )
        try:
            async with app.runner.start(app):
                task_id = await app.runner.submit_new(
                    workflows[0], message, base=await self.env.base()
                )
                return await asyncio.wait_for(app.runner.get_future(task_id), timeout=60)
        finally:
            await nodes.close()


@pytest.fixture
def harness(tmp_path, fake_env) -> Harness:
    return Harness(tmp_path, fake_env)


def chain(step: TaskStep) -> list[TaskStep]:
    steps: list[TaskStep] = []
    current: TaskStep | None = step
    while current is not None:
        steps.append(current)
        current = current.maybe_previous
    return list(reversed(steps))


def prompts(script: Path) -> list[str]:
    return [e["text"] for e in events(script, "prompt")]


async def test_implement_review_done(harness: Harness, project: Path):
    implement = harness.script(
        "implement", [{"shell": COMMIT_HELLO}, transition("review", "feat", "implemented")]
    )
    review = harness.script("review", [transition("done", message="lgtm")])

    result = await harness.run(workflow(IMPLEMENT_REVIEW))

    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None
    produced = [s.produced for s in chain(result.task.step) if isinstance(s, FinalizedTaskStep)]
    produced = [p for p in produced if p is not None]
    assert len(produced) == 2
    assert produced[0] == produced[1]
    revision = produced[0]
    assert (revision.source, revision.name) == ("fake-1", "feat")
    assert git(project, "branch", "--format=%(refname:short)") == "main"  # Nothing on the host
    assert result.task.step.previous.message == "lgtm"

    (implement_prompt,) = prompts(implement)
    assert "## Task\n\nAdd hello()" in implement_prompt
    assert "`host/main`" in implement_prompt
    assert "Implement it." in implement_prompt
    (review_prompt,) = prompts(review)
    assert "## Message\n\nimplemented" in review_prompt
    assert f"`host/fake-1/feat` at {revision.id[:12]}" in review_prompt
    assert {e["config_id"]: e["value"] for e in events(implement, "set_config")} == {
        "model": "m2",
        "thought_level": "high",
    }
    assert [e["mode"] for e in events(review, "set_mode")] == ["bypassPermissions"]

    # The task stopped: its containers are gone and forgotten.
    assert await harness.store.containers(result.task.task_id) == []
    assert harness.env.live_instances() == []


async def test_agent_that_never_transitions_fails(harness: Harness):
    implement = harness.script("implement", [{"say": "thinking"}])
    harness.script("review")

    result = await harness.run(workflow(IMPLEMENT_REVIEW))

    assert isinstance(result, StopAction)
    assert "did not transition" in result.task.step.message
    assert result.task.step.exception is not None
    texts = prompts(implement)
    assert len(texts) == AgentState.MAX_HINTS + 1
    assert texts[1:] == [HINT] * AgentState.MAX_HINTS


async def test_failed_transition_is_reported_to_the_agent(harness: Harness):
    implement = harness.script(
        "implement",
        [{"shell": "echo wip > wip.txt"}, transition("review", "main")],
        [{"shell": "git add wip.txt && git commit -qm wip"}, transition("review", "main")],
    )
    harness.script("review", [transition("done")])

    result = await harness.run(workflow(IMPLEMENT_REVIEW))

    assert isinstance(result, StopAction)
    assert result.task.step.exception is None
    first, second = events(implement, "call")
    assert first["is_error"] and "uncommitted" in first["text"]
    assert not second["is_error"]
    assert prompts(implement)[1] == HINT


async def test_handing_off_what_is_not_a_local_branch_is_refused(harness: Harness):
    implement = harness.script(
        "implement",
        [{"shell": COMMIT_HELLO}, transition("review", "HEAD")],
        [transition("review", "feat")],
    )
    harness.script("review", [transition("done")])

    result = await harness.run(workflow(IMPLEMENT_REVIEW))

    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None
    first, second = events(implement, "call")
    assert first["is_error"] and "not a branch name" in first["text"]
    assert not second["is_error"]
    produced = result.task.latest_produced()
    assert produced is not None and produced.name == "feat"


async def test_review_sends_back_to_same_container(harness: Harness):
    implement = harness.script(
        "implement",
        [{"shell": COMMIT_HELLO}, transition("review", "feat")],
        [{"shell": COMMIT_DOCSTRING}, transition("review", "$START", "documented")],
    )
    review = harness.script(
        "review",
        [transition("implement", message="please document hello")],
        [transition("done", message="lgtm")],
    )

    result = await harness.run(workflow(IMPLEMENT_REVIEW))

    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None
    assert len(events(implement, "new_session")) == 1
    assert len({e["pid"] for e in events(implement, "prompt")}) == 1
    first, second = prompts(implement)
    assert "## Task" in first
    assert "## Task" not in second
    assert "## Message\n\nplease document hello" in second
    assert "## Start from\n\n`feat`" in second  # Its own branch, not an import

    assert len(events(review, "new_session")) == 1
    review_second = prompts(review)[1]
    assert "## Message\n\ndocumented" in review_second

    final = result.task.latest_produced()
    assert final is not None
    assert (final.source, final.name) == ("fake-1", "feat")
    clone = harness.env.root / final.source  # Not on the host: it was never landed
    assert "Document hello" in git(clone, "log", "-1", "--format=%s", final.id)


async def test_shared_role_moves_to_a_state_with_other_transitions(harness: Harness):
    # One conversation through two states: the tool list read at session/new must serve both.
    work = harness.script(
        "work",
        [{"shell": COMMIT_HELLO}, transition("polish", "feat")],
        [{"call": "current_state", "args": {}}, transition("done", "$START")],
    )
    states = {
        "agent:draft": agent_state("implementer", ["polish"], role="work", prompt="Draft it."),
        "agent:polish": agent_state("implementer", ["done"], role="work", prompt="Polish it."),
        "terminal:done": {},
    }

    result = await harness.run(workflow(states, initial="draft"))

    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None
    (session,) = events(work, "new_session")
    assert {"transition", "current_state", "spawn_workflow"} <= set(session["tools"])
    first, second = prompts(work)
    assert "Next states: polish" in first
    assert "Polish it." in second  # A new state's instructions, though the conversation continues
    assert "Next states: done" in second
    assert "## Task" not in second
    described = [e for e in events(work, "call") if e["tool"] == "current_state"]
    assert len(described) == 1
    assert not described[0]["is_error"]
    assert "polish" in described[0]["text"]
    assert "Next states: done" in described[0]["text"]


async def test_fresh_reentry_gets_new_container(harness: Harness):
    implement = harness.script(
        "implement",
        [{"shell": COMMIT_HELLO}, transition("review", "feat")],
        [transition("review")],
    )
    harness.script(
        "review",
        [transition("implement", message="again")],
        [transition("done")],
    )
    states = dict(IMPLEMENT_REVIEW)
    states["agent:implement"] = agent_state("implementer", ["review"], fresh=True)

    result = await harness.run(workflow(states))

    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None
    sessions = events(implement, "new_session")
    assert len(sessions) == 2
    assert sessions[0]["cwd"] != sessions[1]["cwd"]
    second = prompts(implement)[1]
    assert "## Task" in second  # A new conversation gets the full prompt
    assert "`host/fake-1/feat`" in second


async def test_model_mismatch_fails_the_step(harness: Harness):
    harness.script("implement", [transition("review", "main")])
    harness.script("review")
    agents = {**AGENTS, "implementer": AgentSpec(name="implementer", harness="pi", model="gpt-9")}

    result = await harness.run(workflow(IMPLEMENT_REVIEW), agents=agents)

    assert isinstance(result, StopAction)
    assert "model 'gpt-9' not offered; available: m1, m2" in result.task.step.message


async def test_user_state_pauses(harness: Harness):
    harness.script("implement", [{"shell": COMMIT_HELLO}, transition("approve", "feat")])
    flow = workflow(
        {
            "agent:implement": agent_state("implementer", ["approve"]),
            "user:approve": {"transitions": ["implement", "done"], "prompt": "Ship it?"},
            "terminal:done": {},
        }
    )

    result = await harness.run(flow)

    assert isinstance(result, PendingAction), result
    assert result.prompt == "Ship it?"
    assert result.task.step.state_name == "approve"
    assert result.task.step.start == result.task.latest_produced()


async def test_spawn_and_join(harness: Harness):
    harness.script(
        "dispatch",
        [
            {"call": "spawn_workflow", "args": {"workflow_name": "fixer", "message": "fix it"}},
            transition("merge", message="dispatched"),
        ],
    )
    harness.script(
        "fix",
        [
            {
                "shell": "git checkout -q -b fix && echo fixed > fix.txt && git add . && git commit -qm fix"
            },
            transition("done", "fix", "fixed"),
        ],
    )
    merge = harness.script("merge", [transition("done", message="merged")])
    parent = workflow(
        {
            "agent:dispatch": agent_state("implementer", ["merge"]),
            "agent:merge": agent_state("reviewer", ["done"]),
            "terminal:done": {},
        },
        "parent",
        "dispatch",
    )
    child = workflow(
        {"agent:fix": agent_state("implementer", ["done"]), "terminal:done": {}}, "fixer", "fix"
    )

    result = await harness.run(parent, child)

    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None
    (merge_prompt,) = prompts(merge)
    assert "## Child results" in merge_prompt
    child_import = next(r for r in result.task.step.previous.imports)
    assert child_import.name == "fix"
    assert f"branch `host/{child_import.source}/fix`" in merge_prompt
    child_records = [e for e in events(harness.scripts["fix"], "new_session")]
    assert len(child_records) == 1


async def test_child_from_a_parent_branch_hands_work_box_to_box(harness: Harness, project: Path):
    harness.script(
        "dispatch",
        [
            {
                "shell": "git checkout -q -b wip && echo a > a.txt && git add . && git commit -qm wip"
            },
            {
                "call": "spawn_workflow",
                "args": {"workflow_name": "fixer", "message": "build on it", "branch": "wip"},
            },
            transition("merge", "wip", "dispatched"),
        ],
    )
    fix = harness.script(
        "fix",
        [
            {
                "shell": "git checkout -q -b fix $START && echo b > b.txt && git add . && git commit -qm fix"
            },
            transition("done", "fix", "fixed"),
        ],
    )
    merge = harness.script(
        "merge", [{"shell": "git log --format=%s --remotes='host/*/fix'"}, transition("done")]
    )
    parent = workflow(
        {
            "agent:dispatch": agent_state("implementer", ["merge"]),
            "agent:merge": agent_state("reviewer", ["done"]),
            "terminal:done": {},
        },
        "parent",
        "dispatch",
    )
    child = workflow(
        {"agent:fix": agent_state("implementer", ["done"]), "terminal:done": {}}, "fixer", "fix"
    )

    result = await harness.run(parent, child)

    assert isinstance(result, StopAction), result
    assert result.task.step.exception is None
    (fix_prompt,) = prompts(fix)
    assert "## Start from\n\n`host/fake-1/wip`" in fix_prompt
    (log,) = events(merge, "shell")
    assert log["output"].split() == ["fix", "wip", "Update", "README.md"]
    assert git(project, "branch", "--format=%(refname:short)") == "main"


async def test_agent_that_takes_too_long_fails_the_step(harness: Harness):
    harness.script("implement", [{"say": "thinking"}, {"sleep": 60}])
    harness.script("review")
    states = dict(IMPLEMENT_REVIEW)
    states["agent:implement"] = agent_state("implementer", ["review"], timeout=0.5)

    result = await harness.run(workflow(states))

    assert isinstance(result, StopAction)
    assert "did not transition within 0.5s" in result.task.step.message
    assert result.task.step.exception is not None


async def test_agent_process_dying_mid_turn_fails_the_step(harness: Harness):
    harness.script("implement", [{"say": "starting"}, {"exit": 3}])
    harness.script("review")

    result = await harness.run(workflow(IMPLEMENT_REVIEW))

    assert isinstance(result, StopAction)
    assert "exited with code 3" in result.task.step.message
    # A failed task keeps its containers, to look into or to resume in.
    (record,) = await harness.store.containers(result.task.task_id)
    assert harness.env.live_instances() == [record.instance]

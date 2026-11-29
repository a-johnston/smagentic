import shutil
from pathlib import Path

import pytest

from smagentic.agents import AgentSpec
from smagentic.environments import ContainerKey
from smagentic.nodes import Nodes
from smagentic.store import MemoryTaskStore, TaskStore
from tests.fakes.sessions import FakeSessionOpener

AGENT = AgentSpec(name="implementer", harness="pi", model="m2", effort="high")
KEY = ContainerKey("task-1", "work", "implement")


@pytest.fixture
def store() -> TaskStore:
    return MemoryTaskStore()


@pytest.fixture
def opener() -> FakeSessionOpener:
    return FakeSessionOpener()


@pytest.fixture(autouse=True)
def scripts(fake_env):
    fake_env.scripts = {"implement": "impl.json", "review": "review.json"}


@pytest.fixture
async def nodes(store, fake_env, opener):
    manager = Nodes(store, {"work": fake_env}, open_session=opener)
    yield manager
    await manager.close()


async def test_enter_twice_reuses_container_and_session(nodes, store, opener, fake_env):
    first = await nodes.enter(KEY, AGENT, fresh=False)
    assert first.new_conversation
    assert await store.get_container(*KEY) == first.record
    (session,) = opener.opened
    assert session.command == fake_env.acp_command(first.record)
    assert session.kwargs["cwd"] == first.record.workdir
    assert session.kwargs["model"] == "m2"
    assert session.kwargs["effort"] == "high"
    assert session.kwargs["mcp_url"] == first.tools.url("127.0.0.1")
    assert len(session.kwargs["token"]) >= 32

    second = await nodes.enter(KEY, AGENT, fresh=False)
    assert second is first
    assert not second.new_conversation
    assert len(opener.opened) == 1


async def test_fresh_gives_new_container_and_session(nodes, opener, fake_env):
    first = await nodes.enter(KEY, AGENT, fresh=False)

    second = await nodes.enter(KEY, AGENT, fresh=True)
    assert second.record.instance != first.record.instance
    assert second.new_conversation
    assert len(opener.opened) == 2
    assert not opener.opened[0].alive
    assert fake_env.released(first.record)


async def test_two_roles_two_containers(nodes, store):
    a = await nodes.enter(KEY, AGENT, fresh=False)
    b = await nodes.enter(KEY._replace(role="review"), AGENT, fresh=False)
    assert a.record.instance != b.record.instance
    assert len(await store.containers("task-1")) == 2


async def test_restart_reuses_container_with_new_conversation(store, fake_env, opener):
    first_nodes = Nodes(store, {"work": fake_env}, open_session=opener)
    first = await first_nodes.enter(KEY, AGENT, fresh=False)
    await first_nodes.close()
    assert not opener.opened[0].alive
    assert Path(first.record.workdir).exists()

    second_nodes = Nodes(store, {"work": fake_env}, open_session=opener)
    try:
        second = await second_nodes.enter(KEY, AGENT, fresh=False)
    finally:
        await second_nodes.close()
    assert second.record == first.record
    assert second.new_conversation
    assert len(opener.opened) == 2


async def test_container_removed_behind_our_back_is_replaced(store, fake_env, opener):
    first_nodes = Nodes(store, {"work": fake_env}, open_session=opener)
    first = await first_nodes.enter(KEY, AGENT, fresh=False)
    await first_nodes.close()
    shutil.rmtree(first.record.workdir)

    second_nodes = Nodes(store, {"work": fake_env}, open_session=opener)
    try:
        second = await second_nodes.enter(KEY, AGENT, fresh=False)
    finally:
        await second_nodes.close()
    assert second.record.instance != first.record.instance
    assert await store.get_container(*KEY) == second.record


async def test_stopped_container_is_released_when_replaced(store, fake_env, opener, monkeypatch):
    first_nodes = Nodes(store, {"work": fake_env}, open_session=opener)
    first = await first_nodes.enter(KEY, AGENT, fresh=False)
    await first_nodes.close()

    # Still there but not usable (e.g. a devbox container stopped by a host reboot).
    stopped = first.record.instance

    async def is_alive(record):
        return record.instance != stopped

    monkeypatch.setattr(type(fake_env), "is_alive", lambda self, record: is_alive(record))
    second_nodes = Nodes(store, {"work": fake_env}, open_session=opener)
    try:
        second = await second_nodes.enter(KEY, AGENT, fresh=False)
    finally:
        await second_nodes.close()
    assert second.record.instance != stopped
    assert second.replaced == stopped  # Said, since what it held that wasn't handed off is lost
    assert fake_env.released(first.record)


async def test_dead_session_is_reopened(nodes, opener):
    first = await nodes.enter(KEY, AGENT, fresh=False)
    opener.opened[0].alive = False
    second = await nodes.enter(KEY, AGENT, fresh=False)
    assert second is not first
    assert second.record == first.record
    assert second.new_conversation


async def test_harness_change_replaces_container(nodes, store, fake_env):
    first = await nodes.enter(KEY, AGENT, fresh=False)
    second = await nodes.enter(KEY, AGENT.model_copy(update={"harness": "claude"}), fresh=False)
    assert second.record.instance != first.record.instance
    assert second.record.harness == "claude"
    assert fake_env.released(first.record)


async def test_release_task_releases_only_that_task(nodes, store, opener, fake_env):
    mine = await nodes.enter(KEY, AGENT, fresh=False)
    other = await nodes.enter(ContainerKey("task-2", "work", "implement"), AGENT, fresh=False)
    await nodes.release_task("task-1")
    assert fake_env.released(mine.record)
    assert not fake_env.released(other.record)
    assert not opener.opened[0].alive
    assert opener.opened[1].alive


async def test_close_task_ends_sessions_but_keeps_containers(nodes, store, opener, fake_env):
    mine = await nodes.enter(KEY, AGENT, fresh=False)
    other = await nodes.enter(ContainerKey("task-2", "work", "implement"), AGENT, fresh=False)
    await nodes.close_task("task-1")
    assert not opener.opened[0].alive
    assert opener.opened[1].alive
    assert not fake_env.released(mine.record)
    assert await store.get_container(*KEY) == mine.record

    again = await nodes.enter(KEY, AGENT, fresh=False)  # Back in the same container
    assert again.record == mine.record
    assert again.new_conversation
    assert other.record != mine.record


async def test_failed_session_open_closes_tool_server(store, fake_env):
    async def failing_open(command, **kwargs):
        raise RuntimeError("no agent")

    manager = Nodes(store, {"work": fake_env}, open_session=failing_open)
    with pytest.raises(RuntimeError, match="no agent"):
        await manager.enter(KEY, AGENT, fresh=False)
    assert manager._live == {}

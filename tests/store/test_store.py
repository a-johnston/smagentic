from smagentic.actions import NextAction, PendingAction, PermissionAction, StopAction
from smagentic.messages import PermissionPrompt
from smagentic.permissions import ExecutePermission
from smagentic.store import MemoryTaskStore, status_from_action
from smagentic.task import InitialTaskStep, PendingTaskStep


def _pending(workflow_name: str = "wf") -> PendingTaskStep:
    return InitialTaskStep.create(workflow_name=workflow_name, message="start").next_task("s")


async def test_memory_store_update_and_get():
    store = MemoryTaskStore()
    step = _pending()
    action = NextAction(task=step)
    await store.update(action)
    assert await store.get(step.task_id) is action


async def test_memory_store_update_overwrites():
    store = MemoryTaskStore()
    step = _pending()
    a1 = NextAction(task=step)
    await store.update(a1)
    a2 = PendingAction(task=step, prompt="p", transitions=["done"])
    await store.update(a2)
    assert await store.get(step.task_id) is a2


async def test_memory_store_get_unknown_returns_none():
    store = MemoryTaskStore()
    assert await store.get("no-such-id") is None


async def test_memory_store_has():
    store = MemoryTaskStore()
    step = _pending()
    assert not await store.has(step.task_id)
    await store.update(NextAction(task=step))
    assert await store.has(step.task_id)


async def test_memory_store_list_all():
    store = MemoryTaskStore()
    s1, s2 = _pending(), _pending()
    await store.update(NextAction(task=s1))
    await store.update(NextAction(task=s2))
    ids = {a.task.task_id for a in await store.list_all()}
    assert ids == {s1.task_id, s2.task_id}


def test_status_running():
    assert status_from_action(NextAction(task=_pending())) == "running"


def test_status_pending_input():
    action = PendingAction(task=_pending(), prompt="x", transitions=[])
    assert status_from_action(action) == "pending_input"


def test_status_success():
    finalized = _pending().finalize("ok")
    assert status_from_action(StopAction(task=finalized)) == "success"


def test_status_error():
    try:
        raise ValueError("boom")
    except ValueError as e:
        finalized = _pending().finalize("err", exception=e)
    assert status_from_action(StopAction(task=finalized)) == "error"


def test_status_pending_permission():
    action = PermissionAction(
        task=_pending(),
        prompt=PermissionPrompt(
            title="foo",
            permission=ExecutePermission(allowed=False),
            tool_call_id="tc-1",
        ),
        role="work",
    )
    assert status_from_action(action) == "pending_permission"

import pytest

from smagentic.actions import Action, NextAction, PendingAction, PermissionAction
from smagentic.agents import CommonAgent
from smagentic.agents.permissions import (
    ExecutePermission,
    PathPermission,
    Permissions,
)
from smagentic.context import FileAccess
from smagentic.messages import (
    AssistantMessage,
    PermissionPrompt,
    TextContent,
)
from smagentic.queue import PendingTaskStep
from smagentic.task import FinalizedTaskStep, InitialTaskStep
from smagentic.tool import ToolKind
from smagentic.workflows.fsm import (
    AgentState,
    MethodState,
    StateMachineWorkflow,
    TerminalState,
    UserState,
)
from smagentic.workflows.fsm.agent_state import AgentReentry
from tests.helpers import MockProvider, assert_magic_roundtrip, make_transition_response


def _make_task() -> PendingTaskStep:
    return InitialTaskStep.create("test", "").next_task("state")


async def test_method_state_success():
    def foo():
        return "result!"

    ms = MethodState(fn=foo, to_state="done")
    result = await ms.execute(_make_task())
    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "done"
    assert result.previous.message == "result!"
    assert result.previous.exception is None


async def test_method_state_error_with_error_state(tmp_path):
    def boom():
        raise ValueError("oops")

    ms = MethodState(fn=boom, to_state="done", error_state="handle_error")
    result = await ms.execute(_make_task())
    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "handle_error"
    assert result.previous.message == ""
    assert "ValueError: oops" in str(result.previous.exception)


async def test_method_state_error_without_error_state_finishes(tmp_path):
    def boom():
        raise RuntimeError("fatal")

    state = MethodState(fn=boom, to_state="done")
    step = await state.execute(_make_task())
    assert isinstance(step, FinalizedTaskStep)
    assert step.state_name == "state"
    assert "RuntimeError: fatal" in str(step.exception)


async def test_agent_state_returns_state_result_on_transition(tmp_path):
    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "done"
    assert result.previous.message == "finished"
    assert result.previous.exception is None


async def test_agent_state_raises_on_hint_limit(tmp_path):
    # Provider always returns a text-only response (no tool calls, no transition)
    text_response = AssistantMessage(content=[TextContent(text="thinking...")])
    provider = MockProvider(responses=[text_response] * (AgentState.MAX_HINTS + 1))
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, transitions=["done"], state_prompt="think")
    with pytest.raises(RuntimeError, match="AgentState did not exit correctly"):
        await state.execute(_make_task())


def _make_smw_simple(provider) -> StateMachineWorkflow:
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    return StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, state_prompt="do work", transitions=["done"]),
            "done": TerminalState(),
        },
    )


def test_smw_initial_action():
    workflow = _make_smw_simple(MockProvider())
    task = workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    assert task.state_name == "work"
    assert task.previous.message == "foo"


@pytest.mark.asyncio
async def test_smw_next_routes_agent_to_terminal():
    transition = make_transition_response("done", "finished")
    workflow = _make_smw_simple(MockProvider(responses=[transition]))
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    )
    assert isinstance(action, NextAction)
    assert action.task.state_name == "done"
    assert action.task.previous.message == "finished"
    assert_magic_roundtrip(Action, action)


@pytest.mark.asyncio
async def test_smw_next_routes_to_pending_action_on_user_state():
    provider = MockProvider(responses=[make_transition_response("clarify", "Need clarification")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    agent_state = AgentState(agent=agent, state_prompt="do work", transitions=["clarify", "done"])
    workflow = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": agent_state,
            "clarify": UserState(transitions=["work"], prompt="What do you need?"),
            "done": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "foo"))
    )
    assert isinstance(action, PendingAction)
    assert action.prompt == "What do you need?"
    assert action.transitions == ["work"]
    assert action.task.previous.state_name == "work"
    assert action.task.previous.message == "Need clarification"
    assert_magic_roundtrip(Action, action)


@pytest.mark.asyncio
async def test_smw_next_routes_method_state_success():
    def is_ok() -> str:
        return "ok"

    workflow = StateMachineWorkflow(
        name="test",
        initial_state="validate",
        states={
            "validate": MethodState(fn=is_ok, to_state="done"),
            "done": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "is it ok?"))
    )
    assert isinstance(action, NextAction)
    assert action.task.state_name == "done"
    assert action.task.previous.message == "ok"
    assert_magic_roundtrip(Action, action)


@pytest.mark.asyncio
async def test_smw_next_routes_method_state_error():
    def is_bad() -> str:
        raise ValueError("bad")

    workflow = StateMachineWorkflow(
        name="test",
        initial_state="validate",
        states={
            "validate": MethodState(fn=is_bad, to_state="done", error_state="handle"),
            "done": TerminalState(),
            "handle": TerminalState(),
        },
    )
    action = await workflow.process_step(
        workflow.process_initial_step(InitialTaskStep.create(workflow.name, "is it ok?"))
    )
    assert isinstance(action, NextAction)
    assert action.task.state_name == "handle"
    assert action.task.previous.message == ""
    assert "ValueError: bad" in str(action.task.previous.exception)
    assert_magic_roundtrip(Action, action)


def test_smw_validates_initial_state():
    with pytest.raises(ValueError, match="initial_state"):
        StateMachineWorkflow(
            name="test",
            initial_state="missing",
            states={"done": TerminalState()},
        )


def test_smw_validates_transition_targets():
    agent = CommonAgent(name="agent", provider=MockProvider(), system_prompt="be good")
    with pytest.raises(ValueError, match="unknown state"):
        StateMachineWorkflow(
            name="test",
            initial_state="work",
            states={
                "work": AgentState(
                    agent=agent, state_prompt="do work", transitions=["nonexistent"]
                ),
            },
        )


def test_permission_action_roundtrip():
    task = _make_task()
    action = PermissionAction(
        task=task,
        permission=ExecutePermission(allowed=False),
        tool_call_id="tc-1",
        role="work",
    )
    assert_magic_roundtrip(Action, action)


def test_permission_action_fields():
    task = _make_task()
    perm = ExecutePermission(allowed=False)
    action = PermissionAction(
        task=task,
        permission=perm,
        tool_call_id="tc-1",
        role="work",
    )
    assert action.permission is perm
    assert action.tool_call_id == "tc-1"
    assert action.role == "work"


# --- AgentState permission prompt handling ---


def _make_permission_response() -> AssistantMessage:
    return AssistantMessage(
        content=[
            PermissionPrompt(
                tool_call_id="tc-1",
                title="Bash",
                permission=ExecutePermission(allowed=False),
            )
        ]
    )


async def test_agent_state_returns_permission_action_on_prompt():
    provider = MockProvider(responses=[_make_permission_response()])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    task = _make_task()

    result = await state.execute(task)

    assert isinstance(result, PermissionAction)
    assert result.tool_call_id == "tc-1"
    assert isinstance(result.permission, ExecutePermission)
    assert result.permission.allowed is False
    assert result.role == "state"  # defaults to state_name


async def test_agent_state_permission_action_uses_explicit_role():
    provider = MockProvider(responses=[_make_permission_response()])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"], role="worker")
    task = _make_task()

    result = await state.execute(task)

    assert isinstance(result, PermissionAction)
    assert result.role == "worker"


async def test_agent_state_permission_returns_permission_action():
    """Permission prompt from agent results in a PermissionAction."""
    provider = MockProvider(responses=[_make_permission_response()])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    task = _make_task()

    result = await state.execute(task)

    assert isinstance(result, PermissionAction)
    assert result.task.state_name == task.state_name
    assert result.tool_call_id == "tc-1"


async def test_agent_state_reentry_resolves_permission():
    """On re-entry with AgentReentry, permission is resolved and agent continues."""
    provider = MockProvider(
        responses=[
            _make_permission_response(),
            make_transition_response("done", "finished"),
        ]
    )
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, state_prompt="do work", transitions=["done"])
    task = _make_task()

    # First execute — returns PermissionAction
    perm_action = await state.execute(task)
    assert isinstance(perm_action, PermissionAction)

    # Re-enter with the same task (simulating permission resolution)
    reentry_task = perm_action.task
    result = await state.execute(reentry_task)

    # Should have transitioned
    assert isinstance(result, PendingTaskStep)
    assert result.state_name == "done"
    # AgentReentry should have been consumed (popped) on read
    assert reentry_task.context_get_instance(AgentReentry) is None


async def test_agent_state_merges_accumulated_permissions():
    """Accumulated permissions are merged with base permissions on session."""
    provider = MockProvider(responses=[_make_permission_response()])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(
        agent=agent,
        state_prompt="do work",
        transitions=["done"],
        permissions=Permissions(permissions=[ExecutePermission(allowed=False)]),
    )
    task = _make_task()
    # Add accumulated permission that overrides the base deny
    task.accumulated_permissions["state"] = Permissions(
        permissions=[ExecutePermission(allowed=True)]
    )

    result = await state.execute(task)

    assert isinstance(result, PermissionAction)
    # The accumulated permissions should be carried forward
    assert "state" in result.task.accumulated_permissions


# --- Scratch dir permissions in AgentState ---


async def test_agent_state_scratch_dir_read_permissions():
    """AgentState with file_access=READ injects read permissions for the scratch dir."""
    from smagentic.workflows.fsm.agent_state import _scratch_permissions
    from smagentic.workflows.workflow import ScratchDir

    task = _make_task()
    task.context_put_instance(ScratchDir, ScratchDir(path="/scratch/t1"))

    perms = _scratch_permissions(task, FileAccess.READ)
    kinds = {p.kind for p in perms}
    assert ToolKind.Read in kinds
    assert ToolKind.Search in kinds
    assert ToolKind.Edit not in kinds
    assert all(p.allowed for p in perms)
    # Each should be a glob matching files under the scratch dir
    assert all(isinstance(p, PathPermission) for p in perms)
    read_perm = next(p for p in perms if p.kind == ToolKind.Read)
    assert read_perm.matches(
        PathPermission(path="/scratch/t1/file.txt", kind=ToolKind.Read, allowed=False)
    )


async def test_agent_state_scratch_dir_readwrite_permissions():
    """AgentState with file_access=READ_WRITE injects full write permissions."""
    from smagentic.workflows.fsm.agent_state import _scratch_permissions
    from smagentic.workflows.workflow import ScratchDir

    task = _make_task()
    task.context_put_instance(ScratchDir, ScratchDir(path="/scratch/t1"))

    perms = _scratch_permissions(task, FileAccess.READ_WRITE)
    kinds = {p.kind for p in perms}
    assert ToolKind.Read in kinds
    assert ToolKind.Edit in kinds
    assert ToolKind.Delete in kinds


async def test_agent_state_scratch_dir_none_no_permissions():
    """No scratch dir in context means no extra permissions."""
    from smagentic.workflows.fsm.agent_state import _scratch_permissions

    task = _make_task()
    assert _scratch_permissions(task, FileAccess.READ) == []


async def test_agent_state_file_access_none_no_permissions():
    """file_access=NONE means no scratch permissions even with a scratch dir."""
    from smagentic.workflows.fsm.agent_state import _scratch_permissions
    from smagentic.workflows.workflow import ScratchDir

    task = _make_task()
    task.context_put_instance(ScratchDir, ScratchDir(path="/scratch/t1"))
    assert _scratch_permissions(task, FileAccess.NONE) == []

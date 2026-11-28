import pytest

from smagentic.actions import Action, NextAction, PendingAction
from smagentic.agents import CommonAgent
from smagentic.context import (
    AppContext,
    FileAccess,
    TaskContext,
    get_task_context,
    use_app_context,
    use_task_context,
)
from smagentic.messages import (
    AssistantMessage,
    TextContent,
)
from smagentic.permissions import (
    CommandRule,
    PathRule,
    Permission,
    PermissionKind,
    PermissionKindRule,
    Permissions,
)
from smagentic.task import FinalizedTaskStep, PendingTaskStep, Task
from smagentic.workflows.fsm import (
    AgentState,
    MethodState,
    StateMachineWorkflow,
    TerminalState,
    UserState,
)
from tests.helpers import MockProvider, assert_magic_roundtrip, make_transition_response


def _make_task() -> Task[PendingTaskStep]:
    return Task.create("test", "").map_step(lambda s: s.next_step("state"))


async def test_method_state_success():
    def foo():
        return "result!"

    ms = MethodState(fn=foo, to_state="done")
    result = await ms.execute(_make_task())
    assert isinstance(result.step, PendingTaskStep)
    assert result.step.state_name == "done"
    assert result.step.previous.message == "result!"
    assert result.step.previous.exception is None


async def test_method_state_error_with_error_state(tmp_path):
    def boom():
        raise ValueError("oops")

    ms = MethodState(fn=boom, to_state="done", error_state="handle_error")
    result = await ms.execute(_make_task())
    assert isinstance(result.step, PendingTaskStep)
    assert result.step.state_name == "handle_error"
    assert result.step.previous.message == ""
    assert "ValueError: oops" in str(result.step.previous.exception)


async def test_method_state_error_without_error_state_finishes(tmp_path):
    def boom():
        raise RuntimeError("fatal")

    state = MethodState(fn=boom, to_state="done")
    result = await state.execute(_make_task())
    assert isinstance(result.step, FinalizedTaskStep)
    assert result.step.state_name == "state"
    assert "RuntimeError: fatal" in str(result.step.exception)


async def test_agent_state_returns_state_result_on_transition(tmp_path):
    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, prompt="do work", transitions=["done"])
    result = await state.execute(_make_task())

    assert isinstance(result.step, PendingTaskStep)
    assert result.step.state_name == "done"
    assert result.step.previous.message == "finished"
    assert result.step.previous.exception is None


async def test_agent_state_raises_on_hint_limit(tmp_path):
    # Provider always returns a text-only response (no tool calls, no transition)
    text_response = AssistantMessage(content=[TextContent(text="thinking...")])
    provider = MockProvider(responses=[text_response] * (AgentState.MAX_HINTS + 1))
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    state = AgentState(agent=agent, transitions=["done"], prompt="think")
    with pytest.raises(RuntimeError, match="AgentState did not exit correctly"):
        await state.execute(_make_task())


def _make_smw_simple(provider) -> StateMachineWorkflow:
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    return StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": AgentState(agent=agent, prompt="do work", transitions=["done"]),
            "done": TerminalState(),
        },
    )


def _make_pending_task(workflow: StateMachineWorkflow, message: str) -> Task[PendingTaskStep]:
    task = Task.create(workflow.name, message)
    return task.with_step(workflow.process_initial_step(task.step))


def test_smw_initial_action():
    workflow = _make_smw_simple(MockProvider())
    task = _make_pending_task(workflow, "foo")
    assert task.step.state_name == "work"
    assert task.step.previous.message == "foo"


@pytest.mark.asyncio
async def test_smw_next_routes_agent_to_terminal():
    transition = make_transition_response("done", "finished")
    workflow = _make_smw_simple(MockProvider(responses=[transition]))
    action = await workflow.process_step(_make_pending_task(workflow, "foo"))
    assert isinstance(action, NextAction)
    assert action.task.step.state_name == "done"
    assert action.task.step.previous.message == "finished"
    assert_magic_roundtrip(Action, action)


@pytest.mark.asyncio
async def test_smw_next_routes_to_pending_action_on_user_state():
    provider = MockProvider(responses=[make_transition_response("clarify", "Need clarification")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    agent_state = AgentState(agent=agent, prompt="do work", transitions=["clarify", "done"])
    workflow = StateMachineWorkflow(
        name="test",
        initial_state="work",
        states={
            "work": agent_state,
            "clarify": UserState(transitions=["work"], prompt="What do you need?"),
            "done": TerminalState(),
        },
    )
    action = await workflow.process_step(_make_pending_task(workflow, "foo"))
    assert isinstance(action, PendingAction)
    assert action.prompt == "What do you need?"
    assert action.transitions == ["work"]
    assert action.task.step.previous.state_name == "work"
    assert action.task.step.previous.message == "Need clarification"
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
    action = await workflow.process_step(_make_pending_task(workflow, "is it ok?"))
    assert isinstance(action, NextAction)
    assert action.task.step.state_name == "done"
    assert action.task.step.previous.message == "ok"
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
    action = await workflow.process_step(_make_pending_task(workflow, "is it ok?"))
    assert isinstance(action, NextAction)
    assert action.task.step.state_name == "handle"
    assert action.task.step.previous.message == ""
    assert "ValueError: bad" in str(action.task.step.previous.exception)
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
                "work": AgentState(agent=agent, prompt="do work", transitions=["nonexistent"]),
            },
        )


async def test_agent_state_sets_task_context():
    """AgentState.execute() sets TaskContext for the duration of the agent loop."""
    captured_ctx = None

    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    original_call = CommonAgent.call

    async def capturing_call(self, messages, *extra_tools, session=None):
        nonlocal captured_ctx
        captured_ctx = get_task_context()
        return await original_call(self, messages, *extra_tools, session=session)

    CommonAgent.call = capturing_call  # ty:ignore[invalid-assignment]
    try:
        agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
        state = AgentState(agent=agent, prompt="do work", transitions=["done"])
        task = _make_task()
        await state.execute(task)
    finally:
        CommonAgent.call = original_call

    assert captured_ctx is not None
    assert captured_ctx.task is task
    assert captured_ctx.role == "state"


async def test_agent_state_task_context_uses_explicit_role():
    """TaskContext role reflects AgentState.role when explicitly set."""
    captured_ctx = None

    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    original_call = CommonAgent.call

    async def capturing_call(self, messages, *extra_tools, session=None):
        nonlocal captured_ctx
        captured_ctx = get_task_context()
        return await original_call(self, messages, *extra_tools, session=session)

    CommonAgent.call = capturing_call  # ty:ignore[invalid-assignment]
    try:
        agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
        state = AgentState(agent=agent, prompt="do work", transitions=["done"], role="worker")
        await state.execute(_make_task())
    finally:
        CommonAgent.call = original_call

    assert captured_ctx is not None
    assert captured_ctx.role == "worker"


async def test_agent_state_merges_accumulated_permissions():
    """Accumulated permissions are merged with base permissions on session."""
    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    agent = CommonAgent(name="agent", provider=provider, system_prompt="be good")
    permission = Permission.from_rules(
        PermissionKindRule(kind=PermissionKind.Execute),
        CommandRule(command="ls"),
    )
    state = AgentState(
        agent=agent,
        prompt="do work",
        transitions=["done"],
        permissions=Permissions(permissions=[permission.label(allowed=False)]),
    )
    task = _make_task()
    # Add accumulated permission that overrides the base deny
    task.role_permissions["state"] = Permissions(permissions=[permission.label(allowed=True)])

    result = await state.execute(task)

    assert isinstance(result.step, PendingTaskStep)
    assert result.step.state_name == "done"


async def test_agent_state_scratch_dir_read_permissions():
    """AgentState with file_access=READ injects read permissions for the scratch dir."""
    from smagentic.workflows.fsm.agent_state import _get_default_task_permissions

    task = _make_task()
    app_ctx = AppContext.create()

    with use_app_context(app_ctx):
        use_task_context(TaskContext(task=task, role="test"))
        try:
            perms = list(_get_default_task_permissions(FileAccess.READ))
        finally:
            use_task_context(None)

    kinds = set()
    for lp in perms:
        for rule in lp.permission.rules:
            if isinstance(rule, PermissionKindRule):
                kinds.add(rule.kind)
    assert PermissionKind.Read in kinds
    assert PermissionKind.Search in kinds
    assert PermissionKind.Edit not in kinds
    assert all(lp.allowed for lp in perms)
    # Each permission should include a PathRule
    for lp in perms:
        assert any(isinstance(r, PathRule) for r in lp.permission.rules)
    # Read permission should use scratch:// scheme
    read_lp = next(
        lp
        for lp in perms
        if any(
            isinstance(r, PermissionKindRule) and r.kind == PermissionKind.Read
            for r in lp.permission.rules
        )
    )
    scratch_path = next(r for r in read_lp.permission.rules if isinstance(r, PathRule))
    assert scratch_path.path == "scratch://**"


async def test_agent_state_scratch_dir_readwrite_permissions():
    """AgentState with file_access=READ_WRITE injects full write permissions."""
    from smagentic.workflows.fsm.agent_state import _get_default_task_permissions

    task = _make_task()
    app_ctx = AppContext.create()

    with use_app_context(app_ctx):
        use_task_context(TaskContext(task=task, role="test"))
        try:
            perms = list(_get_default_task_permissions(FileAccess.READ_WRITE))
        finally:
            use_task_context(None)

    kinds = set()
    for lp in perms:
        for rule in lp.permission.rules:
            if isinstance(rule, PermissionKindRule):
                kinds.add(rule.kind)
    assert PermissionKind.Read in kinds
    assert PermissionKind.Edit in kinds
    assert PermissionKind.Delete in kinds


async def test_agent_state_scratch_dir_none_no_permissions():
    """No task context means no extra permissions."""
    from smagentic.workflows.fsm.agent_state import _get_default_task_permissions

    assert list(_get_default_task_permissions(FileAccess.READ)) == []


async def test_agent_state_file_access_none_no_permissions():
    """file_access=NONE means no scratch permissions even with task context."""
    from smagentic.workflows.fsm.agent_state import _get_default_task_permissions

    task = _make_task()
    app_ctx = AppContext.create()

    with use_app_context(app_ctx):
        use_task_context(TaskContext(task=task, role="test"))
        try:
            assert list(_get_default_task_permissions(FileAccess.NONE)) == []
        finally:
            use_task_context(None)


async def test_agent_state_injects_scratch_dir_tool():
    """AgentState with file_access!=NONE injects get_scratch_dir tool."""
    captured_tools: list[str] = []
    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    original_call = CommonAgent.call

    async def capturing_call(self, messages, *extra_tools, session=None):
        captured_tools.extend(t.name for t in extra_tools)
        return await original_call(self, messages, *extra_tools, session=session)

    CommonAgent.call = capturing_call  # ty:ignore[invalid-assignment]
    try:
        agent = CommonAgent(name="agent", provider=provider, system_prompt="test")
        state = AgentState(
            agent=agent, prompt="work", transitions=["done"], file_access=FileAccess.READ
        )
        app_ctx = AppContext.create()
        with use_app_context(app_ctx):
            await state.execute(_make_task())
    finally:
        CommonAgent.call = original_call

    assert "get_scratch_dir" in captured_tools


async def test_agent_state_no_scratch_dir_tool_when_no_file_access():
    """AgentState with file_access=NONE does not inject get_scratch_dir tool."""
    captured_tools: list[str] = []
    provider = MockProvider(responses=[make_transition_response("done", "finished")])
    original_call = CommonAgent.call

    async def capturing_call(self, messages, *extra_tools, session=None):
        captured_tools.extend(t.name for t in extra_tools)
        return await original_call(self, messages, *extra_tools, session=session)

    CommonAgent.call = capturing_call  # ty:ignore[invalid-assignment]
    try:
        agent = CommonAgent(name="agent", provider=provider, system_prompt="test")
        state = AgentState(
            agent=agent, prompt="work", transitions=["done"], file_access=FileAccess.NONE
        )
        app_ctx = AppContext.create()
        with use_app_context(app_ctx):
            await state.execute(_make_task())
    finally:
        CommonAgent.call = original_call

    assert "get_scratch_dir" not in captured_tools


def test_transition_tool_schema_advertises_state_names():
    import jsonschema

    from smagentic.workflows.fsm.agent_state import TransitionCall, make_transition_tool

    tool = make_transition_tool(["review", "done"])
    # Agents (e.g. over MCP) validate arguments against the advertised schema before calling.
    jsonschema.validate({"to_state": "done", "message": "m"}, tool.parameters)
    result = tool.get_callable()(to_state="done", message="m")
    assert result == TransitionCall(to_state="done", message="m")

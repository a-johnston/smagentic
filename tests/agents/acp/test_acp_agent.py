# tests/test_acp_agent.py
from pydantic import Field, PrivateAttr

from smagentic.agents import Session
from smagentic.agents.acp.acp_agent import (
    AcpAgent,
    _build_tool_preamble,
    _format_messages,
    _parse_tool_call_line,
)
from smagentic.agents.acp.transport import AcpTransport
from smagentic.messages import (
    AssistantMessage,
    Message,
    TextContent,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.tool import Tool


class FakeTransport(AcpTransport):
    responses: list[str] = Field(default_factory=list)

    _calls: list[tuple[str, Session]] = PrivateAttr(default_factory=list)
    _closed: bool = PrivateAttr(default=False)

    async def run(self, input: str, session: Session) -> str:
        self._calls.append((input, session))
        return self.responses.pop(0) if self.responses else ""

    async def close(self) -> None:
        self._closed = True


def _make_transition_tool() -> Tool:
    def transition(state: str) -> str:
        """Transition the workflow to the named state.

        Args:
            state: The target state name.
        """
        return state

    return Tool.from_function(transition, return_to_workflow=True)


def test_format_messages_user_message():
    msgs = [UserMessage(message="Hello")]
    assert _format_messages(msgs) == "User: Hello"


def test_format_messages_with_prefix():
    msgs = [UserMessage(message="Hi")]
    result = _format_messages(msgs, prefix="SYSTEM")
    assert result == "SYSTEM\n\nUser: Hi"


def test_format_messages_assistant_message():
    msgs = [AssistantMessage(content=[TextContent(text="Sure")])]
    assert _format_messages(msgs) == "Assistant: Sure"


def test_format_messages_tool_message():
    call = ToolCall(id="t1", name="echo", kwargs={"text": "hi"})
    result = ToolResult(tool_call=call, result="hi")
    msgs = [ToolMessage(tool_results=[result])]
    assert _format_messages(msgs) == "Tool result (echo): hi"


def test_format_messages_skips_empty_assistant():
    msgs = [AssistantMessage()]
    assert _format_messages(msgs) == ""


def test_build_tool_preamble_empty():
    assert _build_tool_preamble([]) == ""


def test_build_tool_preamble_lists_tools():
    tool = _make_transition_tool()
    preamble = _build_tool_preamble([tool])
    assert "TOOL_CALL:" in preamble
    assert "transition" in preamble
    assert "state" in preamble


def test_parse_tool_call_no_match():
    assert _parse_tool_call_line("Just some text") is None


def test_parse_tool_call_empty():
    assert _parse_tool_call_line("") is None


def test_parse_tool_call_valid():
    result = _parse_tool_call_line('TOOL_CALL: transition({"state": "done"})')
    assert result == ("transition", {"state": "done"})


def test_parse_tool_call_with_surrounding_text():
    text = 'I think we should move on.\nTOOL_CALL: transition({"state": "review"})\nThat is all.'
    result = _parse_tool_call_line(text)
    assert result == ("transition", {"state": "review"})


def test_parse_tool_call_malformed_json():
    result = _parse_tool_call_line("TOOL_CALL: transition({bad json})")
    assert result is None


def test_parse_tool_call_nested_args():
    result = _parse_tool_call_line('TOOL_CALL: foo({"a": {"b": 1}})')
    assert result == ("foo", {"a": {"b": 1}})


# --- call() behaviour ---


async def test_call_no_tool_call_returns_message_and_empty_list():
    transport = FakeTransport(responses=["Hello, I am an ACP agent."])
    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="Hi")]
    session = Session()

    response, results = await agent.call(messages, session=session)

    assert isinstance(response, AssistantMessage)
    assert results == []
    assert len(messages) == 2  # UserMessage + AssistantMessage appended
    assert session.messages_sent_count == 2


async def test_call_tool_call_returns_tool_result():
    transport = FakeTransport(
        responses=['Transitioning.\nTOOL_CALL: transition({"state": "done"})']
    )

    def transition(state: str) -> str:
        return state

    transition_tool = Tool.from_function(transition, return_to_workflow=True)

    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="proceed")]
    session = Session()

    response, results = await agent.call(messages, transition_tool, session=session)

    assert len(results) == 1
    assert results[0].return_to_workflow is True
    assert results[0].tool_call.name == "transition"
    assert results[0].tool_call.kwargs == {"state": "done"}


async def test_call_unknown_tool_returns_error_result():
    transport = FakeTransport(responses=['TOOL_CALL: nonexistent({"x": 1})'])
    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="go")]
    session = Session()

    response, results = await agent.call(messages, session=session)

    assert len(results) == 1
    assert results[0].is_error is True
    assert "nonexistent" in results[0].result


class _ErrorTransport(FakeTransport, key="error"):
    """FakeTransport that always raises RuntimeError on run()."""

    error_msg: str = "kaboom"

    async def run(self, input: str, session: Session) -> str:
        raise RuntimeError(self.error_msg)


async def test_call_transport_error_returns_error_message():
    transport = _ErrorTransport(error_msg="kaboom")
    agent = AcpAgent(name="bot", transport=transport)

    response, results = await agent.call([UserMessage(message="hi")], session=Session())

    assert results == []
    assert "ACP error" in next((c.text for c in response.get_content(TextContent)), "")


async def test_call_transport_error_does_not_increment_messages_sent():
    transport = _ErrorTransport(error_msg="fail")
    agent = AcpAgent(name="bot", transport=transport)
    session = Session()

    await agent.call([UserMessage(message="hi")], session=session)

    assert session.messages_sent_count == 0  # not incremented on error


async def test_call_sends_only_new_messages_on_second_call():
    """Messages already sent are not re-sent; only new messages go to transport."""
    transport = FakeTransport(responses=["First response.", "Second response."])
    agent = AcpAgent(name="bot", transport=transport)
    session = Session()
    messages: list[Message] = [UserMessage(message="first")]

    await agent.call(messages, session=session)
    first_input, _ = transport._calls[0]
    assert "first" in first_input

    messages.append(UserMessage(message="second"))
    await agent.call(messages, session=session)
    second_input, _ = transport._calls[1]

    assert "second" in second_input
    assert "first" not in second_input


async def test_call_includes_tool_preamble_in_input():
    transport = FakeTransport(responses=["No tool needed."])

    def transition(state: str) -> str:
        """Transition workflow."""
        return state

    transition_tool = Tool.from_function(transition, return_to_workflow=True)

    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="go")]
    await agent.call(messages, transition_tool, session=Session())

    call_input, _ = transport._calls[0]
    assert "TOOL_CALL:" in call_input
    assert "transition" in call_input


async def test_call_tool_execution_error_returns_error_result():
    transport = FakeTransport(responses=['TOOL_CALL: boom({"x": 1})'])

    def boom(x: int) -> str:
        raise ValueError("kaboom")

    boom_tool = Tool.from_function(boom, return_to_workflow=True)

    agent = AcpAgent(name="bot", transport=transport)
    response, results = await agent.call([UserMessage(message="go")], boom_tool, session=Session())

    assert len(results) == 1
    assert results[0].is_error is True
    assert "kaboom" in results[0].result


async def test_call_non_workflow_tool_continues_loop():
    """A tool without return_to_workflow causes a second transport.run() call."""
    transport = FakeTransport(
        responses=[
            'TOOL_CALL: lookup({"key": "foo"})',
            "The value is bar.",
        ]
    )

    def lookup(key: str) -> str:
        return "bar"

    lookup_tool = Tool.from_function(lookup, return_to_workflow=False)

    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="what is foo?")]

    response, results = await agent.call(messages, lookup_tool, session=Session())

    assert len(transport._calls) == 2
    assert results == []
    assert "bar" in next((c.text for c in response.get_content(TextContent)), "")
    second_input, _ = transport._calls[1]
    assert "Tool result (lookup)" in second_input


async def test_close_delegates_to_transport():
    transport = FakeTransport()
    agent = AcpAgent(name="bot", transport=transport)
    await agent.close()
    assert transport._closed is True


def test_acp_agent_exported_from_package():
    from smagentic import AcpAgent as _AcpAgent  # noqa: PLC0415

    assert _AcpAgent is AcpAgent


# --- PermissionRequestSignal and create_session() ---

from unittest.mock import MagicMock  # noqa: E402

import pytest  # noqa: E402
from acp.interfaces import PermissionOption, ToolCallUpdate  # noqa: E402

from smagentic.agents.acp.acp_agent import PermissionRequestSignal  # noqa: E402
from smagentic.agents.acp.transport import PermissionPrompt  # noqa: E402
from smagentic.tool import ToolKind  # noqa: E402


class _MockTransport(AcpTransport):
    def __init__(self, results: list) -> None:
        super().__init__()
        self._results = list(results)
        self._call_count = 0
        self._resume_session: Session | None = None

    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        result = self._results[self._call_count]
        self._call_count += 1
        if session.session_id is None:
            session.session_id = "mock-session"
        if isinstance(result, PermissionPrompt):
            self._resume_session = session
        return result

    async def close(self) -> None:
        pass


def _make_prompt() -> PermissionPrompt:
    return PermissionPrompt(
        permission_id="perm-1",
        title="Bash",
        kind=ToolKind.Execute,
        options=[PermissionOption(kind="allow_once", name="allow once", option_id="opt-1")],
        tool_call=MagicMock(spec=ToolCallUpdate),
        _resolve=lambda opt: None,
    )


async def test_acp_agent_raises_permission_signal_on_prompt():
    transport = _MockTransport(results=[_make_prompt()])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    with pytest.raises(PermissionRequestSignal) as exc_info:
        await agent.call([UserMessage(message="do something")])

    assert exc_info.value.prompt.permission_id == "perm-1"


async def test_acp_agent_create_session_default():
    transport = _MockTransport(results=[])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")
    session = agent.create_session()
    assert session.session_id is None
    assert session.messages_sent_count == 0


async def test_acp_agent_create_session_resumes():
    transport = _MockTransport(results=[])
    resumed = Session(session_id="sess-1", messages_sent_count=5)
    transport._resume_session = resumed
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    session = agent.create_session()
    assert session is resumed

    # Second call returns fresh session (resume consumed)
    session2 = agent.create_session()
    assert session2.session_id is None

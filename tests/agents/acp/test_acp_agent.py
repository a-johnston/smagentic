from pydantic import Field, PrivateAttr

from smagentic.agents import Session
from smagentic.agents.acp.acp_agent import AcpAgent, _format_messages
from smagentic.agents.acp.tool_server import ToolCallCapture, ToolServer
from smagentic.agents.acp.transport import AcpTransport
from smagentic.agents.agent import PermissionAgentReentry
from smagentic.messages import (
    AssistantMessage,
    Message,
    PermissionPrompt,
    TextContent,
    ToolCall,
    ToolMessage,
    ToolResult,
    UserMessage,
)
from smagentic.permissions import ExecutePermission
from smagentic.tool import Tool, tool


class FakeTransport(AcpTransport):
    """Fake transport that returns pre-configured responses and tracks set_tools calls."""

    responses: list[str] = Field(default_factory=list)

    _calls: list[tuple[str, Session]] = PrivateAttr(default_factory=list)
    _closed: bool = PrivateAttr(default=False)
    _exiting_results: list[ToolCallCapture] = PrivateAttr(default_factory=list)
    _tool_server: ToolServer = PrivateAttr(default_factory=ToolServer)

    async def create_session(self) -> Session:
        return Session()

    async def cleanup_session(self, session: Session) -> None:
        pass

    async def get_tool_server(self, session: Session) -> ToolServer:
        self._tool_server._exiting_results = self._exiting_results
        return self._tool_server

    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        pass

    async def run(self, input: str, session: Session) -> str:
        self._calls.append((input, session))
        return self.responses.pop(0) if self.responses else ""

    async def close(self) -> None:
        self._closed = True


def _make_transition_tool() -> Tool:
    @tool(return_to_workflow=True)
    def transition(state: str) -> str:
        """Transition the workflow to the named state.

        Args:
            state: The target state name.
        """
        return state

    return transition


# -- _format_messages tests --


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


# -- AcpAgent.call() tests --


async def test_call_no_exiting_results_returns_message_and_empty_list():
    transport = FakeTransport(responses=["Hello, I am an ACP agent."])
    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="Hi")]
    session = Session()

    response, results = await agent.call(messages, session=session)

    assert isinstance(response, AssistantMessage)
    assert results == []
    assert len(messages) == 2  # UserMessage + AssistantMessage appended
    assert session.messages_sent_count == 2


async def test_call_pushes_tools_to_transport():
    transport = FakeTransport(responses=["No tool call."])
    transition_tool = _make_transition_tool()
    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="go")]

    session = agent.create_session()
    await agent.call(messages, transition_tool, session=session)
    tool_server = await agent.transport.get_tool_server(session)

    assert tool_server._tools == {"transition": transition_tool}


class _ExitingTransport(FakeTransport, key="exiting"):
    """FakeTransport that simulates exiting results after run()."""

    _capture: ToolCallCapture | None = PrivateAttr(default=None)

    async def run(self, input: str, session: Session) -> str:
        result = await super().run(input, session)
        if self._capture is not None:
            self._exiting_results.append(self._capture)
        return result


async def test_call_with_exiting_result_returns_tool_results():
    """When the ToolServer captures a return_to_workflow call, it surfaces as ToolResult."""
    transition_tool = _make_transition_tool()
    transport = _ExitingTransport(responses=["Transitioning now."])
    transport._capture = ToolCallCapture(
        tool=transition_tool,
        arguments={"state": "done"},
        result="done",
    )

    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="proceed")]
    session = Session()

    response, results = await agent.call(messages, transition_tool, session=session)

    assert len(results) == 1
    assert results[0].return_to_workflow is True
    assert results[0].tool_call.name == "transition"
    assert results[0].result == "done"


async def test_call_exiting_result_with_error():
    """ToolCallCapture with an error is surfaced as an error ToolResult."""
    transition_tool = _make_transition_tool()
    transport = _ExitingTransport(responses=["Trying."])
    transport._capture = ToolCallCapture(
        tool=transition_tool,
        arguments={"state": "done"},
        result=None,
        error=ValueError("kaboom"),
    )

    agent = AcpAgent(name="bot", transport=transport)
    response, results = await agent.call(
        [UserMessage(message="go")], transition_tool, session=Session()
    )

    assert len(results) == 1
    assert results[0].is_error is True
    assert "kaboom" in results[0].result


class _ErrorTransport(FakeTransport, key="error"):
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


async def test_call_does_not_include_tool_preamble():
    """Tools are pushed via set_tools, not embedded in the text input."""
    transport = FakeTransport(responses=["No tool needed."])
    transition_tool = _make_transition_tool()

    agent = AcpAgent(name="bot", transport=transport)
    messages: list[Message] = [UserMessage(message="go")]
    await agent.call(messages, transition_tool, session=Session())

    call_input, _ = transport._calls[0]
    assert "TOOL_CALL:" not in call_input
    assert "transition" not in call_input


async def test_close_delegates_to_transport():
    transport = FakeTransport()
    agent = AcpAgent(name="bot", transport=transport)
    await agent.close()
    assert transport._closed is True


class _PromptTransport(AcpTransport):
    def __init__(self, results: list) -> None:
        super().__init__()
        self._results = list(results)
        self._call_count = 0
        self._resolved: dict[str, bool] = {}
        self._tool_server = ToolServer()

    async def create_session(self) -> Session:
        return Session(session_id="mock-session")

    async def cleanup_session(self, session: Session) -> None:
        raise NotImplementedError

    async def get_tool_server(self, session: Session) -> ToolServer:
        return self._tool_server

    async def run(self, input: str, session: Session) -> str | PermissionPrompt:
        result = self._results[self._call_count]
        self._call_count += 1
        return result

    async def close(self) -> None:
        pass

    def resolve_permission(self, tool_call_id: str, allowed: bool) -> None:
        self._resolved[tool_call_id] = allowed


async def test_acp_agent_returns_permission_prompt_in_message():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    transport = _PromptTransport(results=[prompt])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    response, results = await agent.call([UserMessage(message="do something")])

    assert results == []
    found = response.get_content(PermissionPrompt)
    assert len(found) == 1
    assert found[0].tool_call_id == "tc-1"


async def test_acp_agent_resolve_permission_delegates_to_transport():
    prompt = PermissionPrompt(
        tool_call_id="tc-1",
        title="Bash",
        permission=ExecutePermission(allowed=False),
    )
    transport = _PromptTransport(results=[prompt])
    agent = AcpAgent(name="test", transport=transport, system_prompt="")

    agent.apply_agent_reentry(PermissionAgentReentry(tool_call_id="tc-1", allowed=True))
    assert transport._resolved == {"tc-1": True}

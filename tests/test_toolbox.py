from pydantic import Field, PrivateAttr

from smagentic.agent import Agent
from smagentic.config import Config
from smagentic.messages import AssistantMessage, TextContent, ToolCall, UserMessage
from smagentic.providers import Provider
from smagentic.tool import tool
from smagentic.toolbox import CommonToolbox, Toolbox, _make_toolbox_tools


def test_default_toolbox():
    tb = Toolbox.model_validate(dict(name="search", description="search_tools", tools=[]))
    assert tb == CommonToolbox(name="search", description="search_tools", tools=[])


def test_make_toolbox_tools_returns_two_tools():
    tb = CommonToolbox(name="search", description="search tools")
    tools = _make_toolbox_tools([tb], set())
    assert len(tools) == 2
    assert {t.name for t in tools} == {"open_toolboxes", "close_toolboxes"}


async def test_open_toolboxes_updates_open_set():
    tb = CommonToolbox(name="search", description="find things")
    open_set: set[str] = set()
    open_tool, _ = _make_toolbox_tools([tb], open_set)
    result = await open_tool(names=["search"])
    assert "search" in open_set
    assert "search" in result


async def test_close_toolboxes_updates_open_set():
    tb = CommonToolbox(name="search", description="find things")
    open_set: set[str] = {"search"}
    _, close_tool = _make_toolbox_tools([tb], open_set)
    result = await close_tool(names=["search"])
    assert "search" not in open_set
    assert "search" in result


async def test_open_toolboxes_glob_matching():
    tbs: list[Toolbox] = [
        CommonToolbox(name="code_search", description="search code"),
        CommonToolbox(name="code_run", description="run code"),
        CommonToolbox(name="web_search", description="search web"),
    ]
    open_set: set[str] = set()
    open_tool, _ = _make_toolbox_tools(tbs, open_set)
    await open_tool(names=["code_*"])
    assert open_set == {"code_search", "code_run"}


async def test_open_toolboxes_multiple_patterns():
    tbs: list[Toolbox] = [
        CommonToolbox(name="code_search", description="search code"),
        CommonToolbox(name="web_search", description="search web"),
        CommonToolbox(name="run", description="run things"),
    ]
    open_set: set[str] = set()
    open_tool, _ = _make_toolbox_tools(tbs, open_set)
    await open_tool(names=["code_search", "web_search"])
    assert open_set == {"code_search", "web_search"}


async def test_open_toolboxes_skips_already_open():
    tb = CommonToolbox(name="tb", description="")
    open_set: set[str] = {"tb"}
    open_tool, _ = _make_toolbox_tools([tb], open_set)
    result = await open_tool(names=["tb"])
    assert result == "No matching closed toolboxes"


def test_open_toolboxes_docstring_lists_only_closed():
    tb_open = CommonToolbox(name="open_tb", description="already open")
    tb_closed = CommonToolbox(name="closed_tb", description="not yet open")
    open_set: set[str] = {"open_tb"}
    open_tool, close_tool = _make_toolbox_tools([tb_open, tb_closed], open_set)
    assert "closed_tb" in open_tool.description
    assert "open_tb" not in open_tool.description
    assert "open_tb" in close_tool.description
    assert "closed_tb" not in close_tool.description


async def test_close_toolboxes_no_matching_open():
    tb = CommonToolbox(name="tb", description="")
    open_set: set[str] = set()  # nothing is open
    _, close_tool = _make_toolbox_tools([tb], open_set)
    result = await close_tool(names=["tb"])
    assert result == "No matching open toolboxes"


# ---------------------------------------------------------------------------
# Agent integration tests
# ---------------------------------------------------------------------------


class CapturingProvider(Provider):
    name: str = Field(default="capturing")
    model: str = Field(default="mock")
    responses: list[AssistantMessage]
    calls: list[list[str]] = Field(default_factory=list)
    _index: int = PrivateAttr(default=0)

    async def get_message(self, *, system, messages, tools) -> AssistantMessage:
        self.calls.append([t.name for t in tools])
        r = self.responses[self._index]
        self._index += 1
        return r


async def test_agent_no_toolboxes_has_no_management_tools():
    """Agent without toolboxes does not inject open/close tools."""
    provider = CapturingProvider(responses=[AssistantMessage(content=[TextContent(text="hi")])])
    agent = Agent(name="a", provider=provider)
    await agent.call([UserMessage(message="go")])
    assert "open_toolboxes" not in provider.calls[0]
    assert "close_toolboxes" not in provider.calls[0]


async def test_agent_toolbox_default_closed_hides_tools():
    """Tool from a closed toolbox does not appear in the first LLM call."""

    @tool
    def work() -> str:
        return "done"

    tb = CommonToolbox(name="tb", description="tools", tools=[work], default_open=False)
    provider = CapturingProvider(responses=[AssistantMessage(content=[TextContent(text="hi")])])
    agent = Agent(name="a", provider=provider, toolboxes=[tb])
    await agent.call([UserMessage(message="go")])
    assert "work" not in provider.calls[0]
    assert "open_toolboxes" in provider.calls[0]


async def test_agent_toolbox_default_open_exposes_tools():
    """Tool from a default-open toolbox appears in the first LLM call."""

    @tool
    def work() -> str:
        return "done"

    tb = CommonToolbox(name="tb", description="tools", tools=[work], default_open=True)
    provider = CapturingProvider(responses=[AssistantMessage(content=[TextContent(text="hi")])])
    agent = Agent(name="a", provider=provider, toolboxes=[tb])
    await agent.call([UserMessage(message="go")])
    assert "work" in provider.calls[0]


async def test_agent_opens_toolbox_then_uses_tool():
    """After LLM calls open_toolboxes, the toolbox's tools appear in the next LLM call."""

    @tool
    def work() -> str:
        return "done"

    @tool(return_to_workflow=True)
    def exit_work() -> str:
        return "exit"

    tb = CommonToolbox(name="tb", description="tools", tools=[work, exit_work], default_open=False)
    responses = [
        # Turn 1: LLM opens the toolbox
        AssistantMessage(
            content=[ToolCall(id="t1", name="open_toolboxes", kwargs={"names": ["tb"]})]
        ),
        # Turn 2: LLM uses a tool from the now-open toolbox
        AssistantMessage(content=[ToolCall(id="t2", name="exit_work", kwargs={})]),
    ]
    provider = CapturingProvider(responses=responses)
    agent = Agent(name="a", provider=provider, toolboxes=[tb])
    await agent.call([UserMessage(message="go")])

    # Turn 1: management tools present, toolbox tools absent
    assert "open_toolboxes" in provider.calls[0]
    assert "work" not in provider.calls[0]
    assert "exit_work" not in provider.calls[0]

    # Turn 2: toolbox is open, its tools are now present
    assert "work" in provider.calls[1]
    assert "exit_work" in provider.calls[1]


async def test_agent_open_set_resets_per_call():
    """open_set starts fresh on each call() invocation — a previously opened toolbox is closed again."""

    @tool
    def work() -> str:
        return "done"

    tb = CommonToolbox(name="tb", description="", tools=[work], default_open=False)
    responses = [
        # First call, turn 1: open the toolbox
        AssistantMessage(
            content=[ToolCall(id="t1", name="open_toolboxes", kwargs={"names": ["tb"]})]
        ),
        # First call, turn 2: no tool calls (exits loop)
        AssistantMessage(content=[TextContent(text="ok")]),
        # Second call, turn 1: open_set resets — work should not be present
        AssistantMessage(content=[TextContent(text="ok2")]),
    ]
    provider = CapturingProvider(responses=responses)
    agent = Agent(name="a", provider=provider, toolboxes=[tb])

    await agent.call([UserMessage(message="first")])
    await agent.call([UserMessage(message="second")])

    # Third provider call (index 2) is the second call()'s first LLM turn
    # open_set was reset, so "work" must not be visible
    assert "work" not in provider.calls[2]


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


def _noop_handler() -> str:
    return ""


def test_config_has_toolboxes_field():
    config = Config.model_validate({"toolboxes": {"my_tb": {"description": "a toolbox"}}})
    assert "my_tb" in config.toolboxes
    assert config.toolboxes["my_tb"].description == "a toolbox"
    assert config.toolboxes["my_tb"].default_open is False


async def test_config_toolbox_references_tool_by_name():
    """Toolbox defined after tools in Config can reference a Tool by string name."""
    config = Config.model_validate(
        {
            "tools": {
                "my_tool": {
                    "description": "a tool",
                    "parameters": {"type": "object", "properties": {}},
                    "handler": "tests.test_toolbox._noop_handler",
                }
            },
            "toolboxes": {
                "my_tb": {
                    "description": "box",
                    "tools": ["my_tool"],
                }
            },
        }
    )
    tb_tools = await config.toolboxes["my_tb"].get_tools()
    assert tb_tools == [config.tools["my_tool"]]

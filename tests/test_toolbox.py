from smagentic.agents import CommonAgent
from smagentic.messages import AssistantMessage, TextContent, ToolCall, UserMessage
from smagentic.tool import Tool, tool
from smagentic.toolbox import CommonToolbox, Toolbox, get_toolbox_tools, make_toolbox_tools
from tests.helpers import MockProvider


def test_default_toolbox():
    tb = Toolbox.model_validate(dict(name="search", description="search_tools", tools=[]))
    assert tb == CommonToolbox(name="search", description="search_tools", tools=[])


async def test_open_toolboxes_updates_open_set():
    tb = CommonToolbox(name="search", description="find things")
    open_set: set[str] = set()
    (open_tool,) = make_toolbox_tools([tb], open_set)
    assert open_tool.name == "open_toolboxes"
    result = await open_tool(names=["search"])
    assert "search" in open_set
    assert "search" in result


async def test_close_toolboxes_updates_open_set():
    tb = CommonToolbox(name="search", description="find things")
    open_set = {"search"}
    (close_tool,) = make_toolbox_tools([tb], open_set)
    assert close_tool.name == "close_toolboxes"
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
    (open_tool,) = make_toolbox_tools(tbs, open_set)
    await open_tool(names=["code_*"])
    assert open_set == {"code_search", "code_run"}


async def test_open_toolboxes_multiple_patterns():
    tbs: list[Toolbox] = [
        CommonToolbox(name="code_search", description="search code"),
        CommonToolbox(name="web_search", description="search web"),
        CommonToolbox(name="run", description="run things"),
    ]
    open_set = set()
    (open_tool,) = make_toolbox_tools(tbs, open_set)
    assert open_tool.name == "open_toolboxes"
    await open_tool(names=["code_search", "web_search"])
    assert open_set == {"code_search", "web_search"}


async def test_open_toolboxes_skips_already_open():
    tb_a = CommonToolbox(name="tb_a", description="")
    tb_b = CommonToolbox(name="tb_b", description="")
    open_set = {"tb_a"}
    open_tool, _ = make_toolbox_tools([tb_a, tb_b], open_set)
    result = await open_tool(names=["tb_a"])
    assert result == "No matching closed toolboxes"


async def test_close_toolboxes_skips_already_closed():
    tb_a = CommonToolbox(name="tb_a", description="")
    tb_b = CommonToolbox(name="tb_b", description="")
    open_set = {"tb_a"}
    _, close_tool = make_toolbox_tools([tb_a, tb_b], open_set)
    result = await close_tool(names=["tb_b"])
    assert result == "No matching open toolboxes"


def test_open_toolboxes_docstring_lists_only_closed():
    tb_open = CommonToolbox(name="open_tb", description="already open")
    tb_closed = CommonToolbox(name="closed_tb", description="not yet open")
    open_set: set[str] = {"open_tb"}
    open_tool, close_tool = make_toolbox_tools([tb_open, tb_closed], open_set)
    assert "closed_tb" in open_tool.description
    assert "open_tb" not in open_tool.description
    assert "open_tb" in close_tool.description
    assert "closed_tb" not in close_tool.description


async def test_get_toolbox_tools_open():
    @tool
    def work() -> str:
        return "done"

    tb = CommonToolbox(name="tb", description="tools", tools=[work])
    result = await get_toolbox_tools([tb], {"tb"})
    names = {t.name for t in result}
    assert "work" in names
    assert "close_toolboxes" in names
    assert "open_toolboxes" not in names  # nothing to open


async def test_get_toolbox_tools_closed():
    @tool
    def work() -> str:
        return "done"

    tb = CommonToolbox(name="tb", description="tools", tools=[work])
    result = await get_toolbox_tools([tb], set())
    names = {t.name for t in result}
    assert "work" not in names
    assert "open_toolboxes" in names
    assert "close_toolboxes" not in names


# ---------------------------------------------------------------------------
# Agent integration tests
# ---------------------------------------------------------------------------


def _get_basic_toolbox(default_open: bool = False, *extra: Tool) -> Toolbox:
    @tool
    def work() -> str:
        return "done"

    return CommonToolbox(
        name="tb", description="tools", tools=[work, *extra], default_open=default_open
    )


async def test_agent_no_toolboxes_has_no_management_tools():
    provider = MockProvider(responses=[AssistantMessage(content=[TextContent(text="foo")])])
    agent = CommonAgent(name="a", provider=provider)
    await agent.call(messages=[])

    assert "open_toolboxes" not in provider.tools_in_calls[0]
    assert "close_toolboxes" not in provider.tools_in_calls[0]


async def test_agent_toolbox_default_closed_hides_tools():
    toolbox = _get_basic_toolbox(default_open=False)
    provider = MockProvider(responses=[AssistantMessage(content=[TextContent(text="foo")])])
    agent = CommonAgent(name="a", provider=provider, toolboxes=[toolbox])
    await agent.call(messages=[])

    assert "work" not in provider.tools_in_calls[0]
    assert "open_toolboxes" in provider.tools_in_calls[0]
    assert "close_toolboxes" not in provider.tools_in_calls[0]  # No toolboxes to close


async def test_agent_toolbox_default_open_exposes_tools():
    toolbox = _get_basic_toolbox(default_open=True)
    provider = MockProvider(responses=[AssistantMessage(content=[TextContent(text="foo")])])
    agent = CommonAgent(name="a", provider=provider, toolboxes=[toolbox])
    await agent.call(messages=[])

    assert "work" in provider.tools_in_calls[0]
    assert "open_toolboxes" not in provider.tools_in_calls[0]  # No toolboxes to open
    assert "close_toolboxes" in provider.tools_in_calls[0]


async def test_agent_opens_toolbox_then_uses_tool():
    @tool(return_to_workflow=True)
    def exit_work() -> str:
        return "exit"

    toolbox = _get_basic_toolbox(False, exit_work)
    responses = [
        # Turn 1: Agent opens the toolbox
        AssistantMessage(
            content=[ToolCall(id="t1", name="open_toolboxes", kwargs={"names": ["tb"]})]
        ),
        # Turn 2: Agent uses a tool from the now-open toolbox
        AssistantMessage(content=[ToolCall(id="t2", name="exit_work", kwargs={})]),
    ]
    provider = MockProvider(responses=responses)
    agent = CommonAgent(name="a", provider=provider, toolboxes=[toolbox])
    await agent.call([UserMessage(message="go")])

    # Turn 1: management tools present, toolbox tools absent
    assert "open_toolboxes" in provider.tools_in_calls[0]
    assert "work" not in provider.tools_in_calls[0]
    assert "exit_work" not in provider.tools_in_calls[0]

    # Turn 2: toolbox is open, its tools are now present
    assert "work" in provider.tools_in_calls[1]
    assert "exit_work" in provider.tools_in_calls[1]

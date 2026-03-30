from smagentic.tool import Tool
from smagentic.toolbox import Toolbox, _make_toolbox_tools


def test_toolbox_defaults():
    tb = Toolbox(name="tb", description="a toolbox")
    assert tb.name == "tb"
    assert tb.description == "a toolbox"
    assert tb.tools == []
    assert tb.default_open is False


def test_toolbox_with_tools():
    @Tool.from_function
    def my_tool() -> str:
        return "ok"

    tb = Toolbox(name="tb", description="box", tools=[my_tool])
    assert len(tb.tools) == 1
    assert tb.tools[0].name == "my_tool"


def test_toolbox_default_open_flag():
    tb = Toolbox(name="tb", description="", default_open=True)
    assert tb.default_open is True


def test_make_toolbox_tools_returns_two_tools():
    tb = Toolbox(name="search", description="search tools")
    tools = _make_toolbox_tools([tb], set())
    assert len(tools) == 2
    assert {t.name for t in tools} == {"open_toolboxes", "close_toolboxes"}


async def test_open_toolboxes_updates_open_set():
    tb = Toolbox(name="search", description="find things")
    open_set: set[str] = set()
    open_tool, _ = _make_toolbox_tools([tb], open_set)
    result = await open_tool(names=["search"])
    assert "search" in open_set
    assert "search" in result


async def test_close_toolboxes_updates_open_set():
    tb = Toolbox(name="search", description="find things")
    open_set: set[str] = {"search"}
    _, close_tool = _make_toolbox_tools([tb], open_set)
    result = await close_tool(names=["search"])
    assert "search" not in open_set
    assert "search" in result


async def test_open_toolboxes_glob_matching():
    tbs = [
        Toolbox(name="code_search", description="search code"),
        Toolbox(name="code_run", description="run code"),
        Toolbox(name="web_search", description="search web"),
    ]
    open_set: set[str] = set()
    open_tool, _ = _make_toolbox_tools(tbs, open_set)
    await open_tool(names=["code_*"])
    assert open_set == {"code_search", "code_run"}


async def test_open_toolboxes_multiple_patterns():
    tbs = [
        Toolbox(name="code_search", description="search code"),
        Toolbox(name="web_search", description="search web"),
        Toolbox(name="run", description="run things"),
    ]
    open_set: set[str] = set()
    open_tool, _ = _make_toolbox_tools(tbs, open_set)
    await open_tool(names=["code_search", "web_search"])
    assert open_set == {"code_search", "web_search"}


async def test_open_toolboxes_skips_already_open():
    tb = Toolbox(name="tb", description="")
    open_set: set[str] = {"tb"}
    open_tool, _ = _make_toolbox_tools([tb], open_set)
    result = await open_tool(names=["tb"])
    assert result == "No matching closed toolboxes"


def test_open_toolboxes_docstring_lists_only_closed():
    tb_open = Toolbox(name="open_tb", description="already open")
    tb_closed = Toolbox(name="closed_tb", description="not yet open")
    open_set: set[str] = {"open_tb"}
    open_tool, close_tool = _make_toolbox_tools([tb_open, tb_closed], open_set)
    assert "closed_tb" in open_tool.description
    assert "open_tb" not in open_tool.description
    assert "open_tb" in close_tool.description
    assert "closed_tb" not in close_tool.description

from smagentic.tool import tool


def test_generate_stubs_basic():
    @tool
    def read_file(path: str) -> str:
        """Read the contents of a file.

        Args:
            path: The file path to read.
        """
        ...

    from smagentic.code import generate_stubs

    stubs = generate_stubs([read_file])
    assert "def read_file(path: str) -> str:" in stubs
    assert '"""Read the contents of a file."""' in stubs
    assert "raise NotImplementedError()" in stubs


def test_generate_stubs_multiple_tools_and_optional_params():
    @tool
    def search(query: str, limit: int | None = None) -> str:
        """Search for items.

        Args:
            query: Search query string.
            limit: Max results.
        """
        ...

    @tool
    def delete_item(item_id: int) -> str:
        """Delete an item.

        Args:
            item_id: ID of the item to delete.
        """
        ...

    from smagentic.code import generate_stubs

    stubs = generate_stubs([search, delete_item])

    # search has optional param
    assert "def search(query: str, limit: int | None = None) -> str:" in stubs
    # delete_item has required int param
    assert "def delete_item(item_id: int) -> str:" in stubs
    # Both tools present
    assert stubs.count("def ") == 2


def test_generate_stubs_excludes_exiting_tools():
    @tool
    def normal_tool(x: str) -> str:
        """A normal tool."""
        ...

    @tool(return_to_workflow=True)
    def transition_tool(to_state: str) -> str:
        """An exiting tool."""
        ...

    from smagentic.code import generate_stubs

    stubs = generate_stubs([t for t in [normal_tool, transition_tool] if not t.return_to_workflow])
    assert "normal_tool" in stubs
    assert "transition_tool" not in stubs


async def test_run_code_simple_execution():
    from smagentic.code import make_code_tool

    code_tool = make_code_tool([])
    result = await code_tool.get_callable()(code="1 + 2", goal="add numbers")
    assert "3" in result


async def test_run_code_calls_tool():
    @tool
    def greet(name: str) -> str:
        """Greet someone.

        Args:
            name: Person to greet.
        """
        return f"Hello, {name}!"

    from smagentic.code import make_code_tool

    code_tool = make_code_tool([greet])
    result = await code_tool.get_callable()(
        code='greet("World")',
        goal="test greeting",
    )
    assert "Hello, World!" in result


async def test_run_code_multiple_tool_calls():
    results = []

    @tool
    def append_item(item: str) -> str:
        """Append an item to the list.

        Args:
            item: Item to append.
        """
        results.append(item)
        return f"appended {item}"

    from smagentic.code import make_code_tool

    code_tool = make_code_tool([append_item])
    code = """
append_item("a")
append_item("b")
append_item("c")
"""
    await code_tool.get_callable()(code=code, goal="append items")
    assert results == ["a", "b", "c"]

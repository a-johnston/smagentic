from smagentic.code import generate_stubs, make_code_tool
from smagentic.tool import tool


def test_generate_stubs_basic():
    @tool
    def read_file(path: str) -> str:
        """Read the contents of a file.

        Args:
            path: The file path to read.
        """
        return ""

    stubs = generate_stubs([read_file])
    expected = '''def read_file(path: str) -> str:
    """Read the contents of a file."""
    ...'''
    assert expected in stubs


def test_generate_stubs_multiple_tools_and_optional_params():
    @tool
    def search(query: str, limit: int | None = None) -> str:
        """Search for items.

        Args:
            query: Search query string.
            limit: Max results.
        """
        return ""

    @tool
    def delete_item(item_id: int) -> str:
        """Delete an item.

        Args:
            item_id: ID of the item to delete.
        """
        return ""

    stubs = generate_stubs([search, delete_item])

    # search has optional param
    assert "def search(query: str, limit: int | None = None) -> str:" in stubs
    # delete_item has required int param
    assert "def delete_item(item_id: int) -> str:" in stubs
    # Both tools present
    assert stubs.count("def ") == 2


def test_generate_stubs_nested_types():
    @tool
    def my_tool(
        a: str,
        b: int,
        c: float,
        d: bool,
        e: list[int],
        f: dict[str, list[float]],
    ) -> str:
        """Tool with nested types."""
        return ""

    stubs = generate_stubs([my_tool])
    assert "a: str" in stubs
    assert "b: int" in stubs
    assert "c: float" in stubs
    assert "d: bool" in stubs
    assert "e: list[int]" in stubs
    assert "f: dict[str, list[float]]" in stubs


def test_generate_stubs_excludes_exiting_tools():
    @tool
    def normal_tool(x: str) -> str:
        """A normal tool."""
        return ""

    @tool(return_to_workflow=True)
    def transition_tool(to_state: str) -> str:
        """An exiting tool."""
        return ""

    stubs = generate_stubs([t for t in [normal_tool, transition_tool] if not t.return_to_workflow])
    assert "normal_tool" in stubs
    assert "transition_tool" not in stubs


async def test_run_code_simple_execution():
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

    code_tool = make_code_tool([append_item])
    code = """
append_item("a")
append_item("b")
append_item("c")
"""
    await code_tool.get_callable()(code=code, goal="append items")
    assert results == ["a", "b", "c"]


async def test_run_code_type_check_error():
    @tool
    def add_numbers(a: int, b: int) -> str:
        """Add two numbers.

        Args:
            a: First number.
            b: Second number.
        """
        return str(a + b)

    code_tool = make_code_tool([add_numbers])
    result = await code_tool.get_callable()(
        code='add_numbers("not_a_number", "also_not")',
        goal="test type error",
    )
    assert "Type check error" in result


async def test_run_code_tool_error_handling():
    @tool
    def failing_tool(x: str) -> str:
        """A tool that always fails.

        Args:
            x: Input value.
        """
        raise RuntimeError("something broke")

    code_tool = make_code_tool([failing_tool])
    result = await code_tool.get_callable()(
        code='failing_tool("test")',
        goal="test error handling",
    )
    # The tool error is returned as a string, not raised
    assert "Error: something broke" in result


async def test_run_code_unknown_function():
    code_tool = make_code_tool([])
    result = await code_tool.get_callable()(
        code='nonexistent_function("test")',
        goal="test unknown function",
    )
    assert "Runtime error" in result
    assert "Unknown tool" in result


async def test_run_code_captures_stdout():
    code_tool = make_code_tool([])
    result = await code_tool.get_callable()(
        code='print("hello from sandbox")\n42',
        goal="test stdout",
    )
    assert "hello from sandbox" in result
    assert "42" in result


async def test_run_code_async_tool_handler():
    @tool
    async def async_lookup(key: str) -> str:
        """Look up a value asynchronously.

        Args:
            key: The key to look up.
        """
        return f"value_for_{key}"

    code_tool = make_code_tool([async_lookup])
    result = await code_tool.get_callable()(
        code='async_lookup("foo")',
        goal="test async handler",
    )
    assert "value_for_foo" in result


async def test_run_code_excludes_exiting_tools():
    @tool
    def normal(x: str) -> str:
        """Normal tool.

        Args:
            x: Input.
        """
        return x

    @tool(return_to_workflow=True)
    def exiting(x: str) -> str:
        """Exiting tool.

        Args:
            x: Input.
        """
        return x

    code_tool = make_code_tool([normal, exiting])
    # Calling the exiting tool should fail since it's excluded
    result = await code_tool.get_callable()(
        code='exiting("test")',
        goal="test exiting tool excluded",
    )
    assert "exiting" in result
    assert "error" in result.lower()

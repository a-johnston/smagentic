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

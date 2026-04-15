import textwrap

import pytest

from smagentic.toolboxes.lsp import LspToolbox


@pytest.fixture
def py_project(tmp_path):
    """Minimal Python project for LSP tests."""
    src = tmp_path / "example.py"
    src.write_text(
        textwrap.dedent("""\
        def greet(name: str) -> str:
            return f"hello {name}"

        def main():
            message = greet("world")
            print(message)
    """)
    )
    return tmp_path


async def test_connect_and_close(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    await toolbox.connect()
    assert toolbox._server is not None
    await toolbox.close()
    assert toolbox._server is None


async def test_get_tools_returns_five_tools(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    tools = await toolbox.get_tools()
    assert len(tools) == 5
    names = {t.name for t in tools}
    assert names == {
        "find_definition",
        "find_references",
        "document_symbols",
        "hover_info",
        "workspace_symbols",
    }
    await toolbox.close()


async def test_find_definition(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    tools = await toolbox.get_tools()
    find_def = next(t for t in tools if t.name == "find_definition")

    # Line 5: `message = greet("world")` — "greet" starts at column 15
    result = await find_def.get_callable()(file="example.py", line=5, column=15)
    assert "example.py" in result
    assert ":1:" in result  # definition is on line 1
    await toolbox.close()


async def test_find_references(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    tools = await toolbox.get_tools()
    find_refs = next(t for t in tools if t.name == "find_references")

    # Line 1: `def greet(name: str)` — "greet" starts at column 5
    result = await find_refs.get_callable()(file="example.py", line=1, column=5)
    lines = result.strip().split("\n")
    assert len(lines) >= 2
    await toolbox.close()


async def test_document_symbols(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    tools = await toolbox.get_tools()
    doc_syms = next(t for t in tools if t.name == "document_symbols")

    result = await doc_syms.get_callable()(file="example.py")
    assert "greet" in result
    assert "main" in result
    await toolbox.close()


async def test_hover_info(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    tools = await toolbox.get_tools()
    hover = next(t for t in tools if t.name == "hover_info")

    result = await hover.get_callable()(file="example.py", line=1, column=5)
    assert "greet" in result
    await toolbox.close()


async def test_workspace_symbols(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    tools = await toolbox.get_tools()
    ws_syms = next(t for t in tools if t.name == "workspace_symbols")

    result = await ws_syms.get_callable()(query="greet")
    assert "greet" in result
    await toolbox.close()


async def test_find_definition_no_result(py_project):
    toolbox = LspToolbox(
        name="lsp",
        language="python",
        repository_root=str(py_project),
    )
    tools = await toolbox.get_tools()
    find_def = next(t for t in tools if t.name == "find_definition")

    # Line 3 is a blank line — shouldn't find a definition
    result = await find_def.get_callable()(file="example.py", line=3, column=1)
    assert "No definition found" in result
    await toolbox.close()

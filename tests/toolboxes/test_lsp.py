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

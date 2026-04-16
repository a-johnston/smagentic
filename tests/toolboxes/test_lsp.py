import textwrap

import pytest
import pytest_asyncio

from smagentic.toolboxes.lsp import LspToolbox

pytestmark = pytest.mark.asyncio(loop_scope="module")


@pytest.fixture(scope="module")
def py_project(tmp_path_factory):
    """Minimal Python project for LSP tests, shared across the module."""
    d = tmp_path_factory.mktemp("lsp_project")
    src = d / "example.py"
    src.write_text(
        textwrap.dedent("""\
        def greet(name: str) -> str:
            return f"hello {name}"

        def main():
            message = greet("world")
            print(message)
    """)
    )
    return d


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def toolbox(py_project):
    """Shared LspToolbox — started once for the entire module."""
    tb = LspToolbox(name="lsp", language="python", repository_root=str(py_project))
    await tb.connect()
    yield tb
    await tb.close()


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def tools(toolbox):
    """Tool dict keyed by name, shared across the module."""
    tool_list = await toolbox.get_tools()
    return {t.name: t for t in tool_list}


@pytest.fixture(scope="module")
def example_py(py_project):
    """Absolute path to example.py in the test project."""
    return str(py_project / "example.py")


async def test_get_tools_returns_five_tools(tools):
    assert len(tools) == 5
    assert set(tools) == {
        "find_definition",
        "find_references",
        "document_symbols",
        "hover_info",
        "workspace_symbols",
    }


async def test_find_definition(tools, example_py):
    result = await tools["find_definition"].get_callable()(file=example_py, line=5, column=15)
    assert "example.py" in result
    assert ":1:" in result


async def test_find_references(tools, example_py):
    result = await tools["find_references"].get_callable()(file=example_py, line=1, column=5)
    lines = result.strip().split("\n")
    assert len(lines) >= 2


async def test_document_symbols(tools, example_py):
    result = await tools["document_symbols"].get_callable()(file=example_py)
    assert "greet" in result
    assert "main" in result


async def test_hover_info(tools, example_py):
    result = await tools["hover_info"].get_callable()(file=example_py, line=1, column=5)
    assert "greet" in result


async def test_workspace_symbols(tools):
    result = await tools["workspace_symbols"].get_callable()(query="greet")
    assert "greet" in result


async def test_find_definition_no_result(tools, example_py):
    result = await tools["find_definition"].get_callable()(file=example_py, line=3, column=1)
    assert "No definition found" in result

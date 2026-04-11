from typing import Any

from smagentic.tool import Tool, tool


def get_prop(tool: Tool, name: str) -> dict[str, Any]:
    return tool.parameters["properties"][name]


def test_basic_wrapper_and_calling():
    @tool
    def add(a: int, b: int) -> int:
        return a + b

    assert isinstance(add, Tool)
    assert add.name == "add"
    assert not add.return_to_workflow
    assert add(a=1, b=2) == 3


def test_options_wrapper():
    @tool(name="int_adder", return_to_workflow=True)
    def add(a: int, b: int): ...

    assert isinstance(add, Tool)
    assert add.name == "int_adder"
    assert add.return_to_workflow


def test_param_type_and_docstring_parsing():
    @tool
    def my_tool(path: str, encoding: str | None = None):
        """Read something.

        Args:
            path: The file path.
            encoding: Optional character encoding.
        """
        ...

    assert my_tool.name == "my_tool"
    assert my_tool.description == "Read something."
    assert my_tool.parameters["required"] == ["path"]

    assert get_prop(my_tool, "path")["type"] == "string"
    assert get_prop(my_tool, "path")["description"] == "The file path."

    assert get_prop(my_tool, "encoding")["type"] == "string"
    assert get_prop(my_tool, "encoding")["description"] == "Optional character encoding."


def test_param_with_default_is_not_required():
    @tool
    def my_tool(a: int = 123):
        """Test."""
        ...

    assert "a" not in my_tool.parameters.get("required", [])
    assert get_prop(my_tool, "a")["type"] == "integer"


def test_nullable_param_without_default_is_required():
    @tool
    def my_tool(a: int | None):
        """Test."""
        ...

    assert "a" in my_tool.parameters["required"]
    assert get_prop(my_tool, "a")["type"] == "integer"


def test_type_mapping():
    @tool
    def my_tool(a: str, b: int, c: float, d: bool, e: list[int], f: dict[str, list[float]]): ...

    assert get_prop(my_tool, "a")["type"] == "string"
    assert get_prop(my_tool, "b")["type"] == "integer"
    assert get_prop(my_tool, "c")["type"] == "number"
    assert get_prop(my_tool, "d")["type"] == "boolean"
    assert get_prop(my_tool, "e")["type"] == "array"
    assert get_prop(my_tool, "e")["items"] == {"type": "integer"}
    assert get_prop(my_tool, "f")["type"] == "object"
    assert get_prop(my_tool, "f")["additionalProperties"] == {
        "items": {"type": "number"},
        "type": "array",
    }

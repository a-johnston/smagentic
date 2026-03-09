"""Tests for Tool.from_function."""

from __future__ import annotations

from smagentic.types import Tool


def test_name_from_function():
    def my_tool(x: str) -> str:
        """Do a thing."""
        return x

    tool = Tool.from_function(my_tool)
    assert tool.name == "my_tool"


def test_description_from_docstring():
    def my_tool(x: str) -> str:
        """This is the description."""
        return x

    assert Tool.from_function(my_tool).description == "This is the description."


def test_no_docstring():
    def my_tool(x: str) -> str:
        return x

    tool = Tool.from_function(my_tool)
    assert tool.description == ""
    assert tool.parameters["properties"]["x"]["description"] == ""


def test_param_descriptions_from_args_section():
    def my_tool(path: str, encoding: str) -> str:
        """Read something.

        Args:
            path: The file path.
            encoding: Character encoding.
        """
        return path

    tool = Tool.from_function(my_tool)
    assert tool.parameters["properties"]["path"]["description"] == "The file path."
    assert tool.parameters["properties"]["encoding"]["description"] == "Character encoding."


def test_required_params():
    def my_tool(a: str, b: int) -> str:
        """Do thing."""
        return a

    tool = Tool.from_function(my_tool)
    assert set(tool.parameters["required"]) == {"a", "b"}


def test_optional_param_excluded_from_required():
    def my_tool(path: str, encoding: str | None = None) -> str:
        """Read something.

        Args:
            path: The file path.
            encoding: Optional encoding.
        """
        return path

    tool = Tool.from_function(my_tool)
    assert "path" in tool.parameters["required"]
    assert "encoding" not in tool.parameters["required"]
    assert tool.parameters["properties"]["encoding"]["type"] == "string"


def test_basic_type_mapping():
    def my_tool(a: str, b: int, c: float, d: bool) -> None:
        """Types."""

    props = Tool.from_function(my_tool).parameters["properties"]
    assert props["a"]["type"] == "string"
    assert props["b"]["type"] == "integer"
    assert props["c"]["type"] == "number"
    assert props["d"]["type"] == "boolean"


def test_handler_unpacks_dict():
    def my_tool(x: str) -> str:
        """A tool."""
        return x

    tool = Tool.from_function(my_tool)
    assert tool.handler({"x": "hello"}) == "hello"


def test_usable_as_decorator():
    @Tool.from_function
    def my_tool(x: str) -> str:
        """A tool."""
        return x

    assert isinstance(my_tool, Tool)
    assert my_tool.name == "my_tool"


def test_coerced_from_callable_in_list():
    """Functions convert to Tool when passed via Tool.model_validate (AgentConfig list items)."""
    from smagentic.providers.anthropic import AnthropicProvider
    from smagentic.workflow import AgentConfig

    def greet(name: str) -> str:
        """Say hello.

        Args:
            name: The person's name.
        """
        return f"Hello, {name}"

    provider = AnthropicProvider(model="claude-haiku-4-5-20251001")
    config = AgentConfig(provider=provider, system_prompt="hi", tools=[Tool.model_validate(greet)])
    assert len(config.tools) == 1
    assert isinstance(config.tools[0], Tool)
    assert config.tools[0].name == "greet"


def test_handler_callable():
    @Tool.from_function
    def add(a: int, b: int) -> int:
        """Add two numbers.

        Args:
            a: First number.
            b: Second number.
        """
        return a + b

    assert add.handler({"a": 1, "b": 2}) == 3

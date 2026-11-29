from enum import StrEnum
from typing import Any

import jsonschema
import pytest
from pydantic import ValidationError

from smagentic.tools import Tool


def prop(tool: Tool, name: str) -> dict[str, Any]:
    return tool.parameters["properties"][name]


def test_from_function_schema_and_required():
    def read(path: str, encoding: str | None = None, limit: int = 10) -> str:
        """Read something.

        Args:
            path: The file path.
            encoding: Optional character
                encoding.
            limit: How many.
        Returns:
            The contents.
        """
        return path

    tool = Tool.from_function(read)
    assert tool.name == "read"
    assert tool.description == "Read something."
    assert not tool.exits
    assert tool.parameters["type"] == "object"
    assert tool.parameters["required"] == ["path"]
    assert prop(tool, "path") == {"type": "string", "description": "The file path."}
    assert prop(tool, "encoding")["type"] == "string"
    assert prop(tool, "encoding")["description"] == "Optional character encoding."
    assert prop(tool, "limit")["type"] == "integer"
    assert prop(tool, "limit")["default"] == 10


def test_name_and_exits_options():
    tool = Tool.from_function(lambda: None, name="noop", exits=True)
    assert tool.name == "noop"
    assert tool.exits


def test_type_mapping():
    def f(a: str, b: int, c: float, d: bool, e: list[int], g: dict[str, list[float]]): ...

    tool = Tool.from_function(f)
    assert [prop(tool, x)["type"] for x in "abcdeg"] == [
        "string",
        "integer",
        "number",
        "boolean",
        "array",
        "object",
    ]
    assert prop(tool, "e")["items"] == {"type": "integer"}
    assert prop(tool, "g")["additionalProperties"] == {"items": {"type": "number"}, "type": "array"}


def test_enum_parameter_lists_state_names():
    """Regression (9d6845c): enum values must be the state names, not integers."""
    States = StrEnum("States", {s: s for s in ["review", "done"]})

    def transition(to_state: States, message: str) -> str:
        return f"{to_state}:{message}"

    tool = Tool.from_function(transition)
    assert prop(tool, "to_state")["enum"] == ["review", "done"]
    assert "$defs" not in tool.parameters
    # Clients validate arguments against the advertised schema before calling.
    jsonschema.validate({"to_state": "done", "message": "m"}, tool.parameters)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"to_state": "1", "message": "m"}, tool.parameters)
    assert tool.handler(to_state="done", message="m") == "done:m"


def test_handler_validates_arguments():
    def add(a: int, b: int) -> int:
        return a + b

    tool = Tool.from_function(add)
    assert tool.handler(a="1", b=2) == 3
    with pytest.raises(ValidationError):
        tool.handler(a="x", b=2)


async def test_async_handler():
    async def ping(x: str) -> str:
        return x

    tool = Tool.from_function(ping)
    assert await tool.handler(x="hi") == "hi"

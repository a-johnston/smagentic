import re
from collections.abc import Callable
from inspect import Parameter, getdoc, signature
from typing import Any

from pydantic import BaseModel, validate_call


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Parse a Google-style docstring into (description, {param_name: description}).

    The description is the text before the first section. Args are collected from 'Args:' until
    'Returns:', 'Yields:', or 'Raises:'; those other sections are dropped.
    """
    if not doc:
        return "", {}

    description_lines: list[str] = []
    arg_descriptions: dict[str, str] = {}
    in_args = False
    in_section = False
    last_arg: str | None = None

    for line in doc.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("args:"):
            in_args = in_section = True
        elif lower.startswith(("returns:", "yields:", "raises:")):
            in_args = False
            in_section = True
            last_arg = None
        elif in_args:
            if not stripped:
                continue
            # "param (type): description"  or  "param: description"
            parts = re.split(r"(?:\([^)]*\)|:)\s*", stripped, maxsplit=1)
            if len(parts) == 2 and parts[0] and not parts[0].startswith(" "):
                last_arg = parts[0].strip()
                arg_descriptions[last_arg] = parts[1].strip()
            elif last_arg:
                arg_descriptions[last_arg] += " " + stripped
        elif not in_section:
            description_lines.append(stripped)

    return "\n".join(description_lines).strip(), arg_descriptions


def _inline_refs(node: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    """Replace local `$ref`s with their definitions, so clients see enum values in place."""
    if depth > 32:
        raise ValueError("Tool parameter schema is too deeply nested (recursive model?)")
    if isinstance(node, list):
        return [_inline_refs(item, defs, depth + 1) for item in node]
    if not isinstance(node, dict):
        return node
    if isinstance(ref := node.get("$ref"), str) and ref.startswith("#/$defs/"):
        target = defs[ref.removeprefix("#/$defs/")]
        rest = {k: v for k, v in node.items() if k != "$ref"}
        return _inline_refs({**target, **rest}, defs, depth + 1)
    return {k: _inline_refs(v, defs, depth + 1) for k, v in node.items() if k != "$defs"}


def _collapse_nullable(prop: dict[str, Any]) -> dict[str, Any]:
    """Collapse `anyOf: [X, null]` to X for a cleaner schema."""
    options = prop.get("anyOf")
    if not isinstance(options, list):
        return prop
    non_null = [o for o in options if o.get("type") != "null"]
    if len(non_null) != 1:
        return prop
    rest = {k: v for k, v in prop.items() if k != "anyOf"}
    return {**non_null[0], **rest}


class Tool(BaseModel):
    """A control tool served to agents over MCP."""

    name: str
    description: str
    parameters: dict[str, Any]
    """JSON Schema of the arguments object."""
    handler: Callable[..., Any]
    exits: bool = False
    """Whether a successful call ends the agent's node (see ToolServer.take_exits)."""

    @classmethod
    def from_function(cls, fn: Callable[..., Any], *, name: str = "", exits: bool = False) -> Tool:
        """Build a Tool from a function's signature and Google-style docstring. Arguments are
        validated (and coerced, e.g. to enums) against the signature when the tool is called.

        Args:
            fn: Tool callable, sync or async.
            name: Optional name to use instead of the function's name.
            exits: Whether a successful call ends the agent's node.
        """
        description, arg_descriptions = _parse_docstring(getdoc(fn))
        params = signature(fn).parameters
        tool_name = name or getattr(fn, "__name__", "")
        if not tool_name:
            raise ValueError("Cannot infer tool name for callable")

        # A temporary pydantic model generates the JSON Schema for the parameters.
        annotations = {
            p.name: (p.annotation if p.annotation is not Parameter.empty else str)
            for p in params.values()
        }
        defaults = {p.name: p.default for p in params.values() if p.default is not Parameter.empty}
        namespace = {"__annotations__": annotations, **defaults}
        temp_model = type(tool_name, (BaseModel,), namespace)
        raw = temp_model.model_json_schema()
        schema: dict[str, Any] = _inline_refs(raw, raw.get("$defs", {}))
        schema.pop("title", None)

        properties: dict[str, Any] = {}
        for param_name, prop in schema.get("properties", {}).items():
            prop = _collapse_nullable(prop)
            prop.pop("title", None)
            prop["description"] = arg_descriptions.get(param_name, "")
            properties[param_name] = prop
        schema["properties"] = properties
        # Required params are the ones without a default in the function's signature.
        schema["required"] = [p.name for p in params.values() if p.default is Parameter.empty]

        return cls(
            name=tool_name,
            description=description,
            parameters=schema,
            handler=validate_call(fn),
            exits=exits,
        )


class ToolResult(BaseModel):
    name: str
    arguments: dict[str, Any]
    result: Any

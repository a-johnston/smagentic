"""Core types for smagentic message passing and tool calling."""

from __future__ import annotations

import importlib
import inspect
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    ValidatorFunctionWrapHandler,
    model_validator,
)

# ---------------------------------------------------------------------------
# Content blocks — canonical internal representation
# ---------------------------------------------------------------------------

@dataclass
class TextBlock:
    text: str
    type: Literal["text"] = field(default="text", init=False)


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: Literal["tool_use"] = field(default="tool_use", init=False)


@dataclass
class ToolResultBlock:
    tool_use_id: str
    content: str
    is_error: bool = False
    type: Literal["tool_result"] = field(default="tool_result", init=False)


ContentBlock = TextBlock | ToolUseBlock | ToolResultBlock


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------

@dataclass
class Message:
    role: Literal["user", "assistant"]
    content: str | list[ContentBlock]

    def text(self) -> str:
        """Extract plain text from this message."""
        if isinstance(self.content, str):
            return self.content
        parts = [b.text for b in self.content if isinstance(b, TextBlock)]
        return "\n".join(parts)


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Parse a Google-style docstring into (description, {param_name: description}).

    Recognises an 'Args:' section; stops collecting args at 'Returns:', 'Yields:', or 'Raises:'.
    """
    if not doc:
        return "", {}

    description_lines: list[str] = []
    arg_descriptions: dict[str, str] = {}
    in_args = False
    last_arg: str | None = None

    for line in doc.splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if lower.startswith("args:"):
            in_args = True
        elif lower.startswith(("returns:", "yields:", "raises:")):
            in_args = False
            last_arg = None
        elif in_args:
            if not stripped:
                continue
            # "param (type): description"  or  "param: description"
            parts = re.split(r"(?:\([^)]*\)|:)\s*", stripped, maxsplit=1)
            if len(parts) == 2 and parts[0] and not parts[0].startswith(" "):  # noqa: SIM108
                last_arg = parts[0].strip()
                arg_descriptions[last_arg] = parts[1].strip()
            elif last_arg:
                arg_descriptions[last_arg] += " " + stripped
        else:
            description_lines.append(stripped)

    return "\n".join(description_lines).strip(), arg_descriptions


def _resolve_handler(v: Any) -> Any:
    """Accept a dotted import path string or a plain callable."""
    if isinstance(v, str):
        module_path, _, attr = v.rpartition(".")
        if not module_path:
            raise ValueError(f"Cannot import '{v}': must be a dotted path like 'pkg.mod.fn'")
        mod = importlib.import_module(module_path)
        return getattr(mod, attr)
    return v


class Tool(BaseModel):
    """A tool available to an agent."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema object
    handler: Annotated[Any, BeforeValidator(_resolve_handler)]

    @model_validator(mode="wrap")
    @classmethod
    def _coerce_callable(cls, data: Any, handler: ValidatorFunctionWrapHandler) -> Tool:
        if callable(data) and not isinstance(data, dict):
            return cls.from_function(data)
        return handler(data)

    @classmethod
    def from_function(cls, func: Callable[..., Any]) -> Tool:
        """Build a Tool from a Python function using its signature and docstring.

        The function's name becomes the tool name. Its top-level docstring becomes
        the tool description. An 'Args:' section in the docstring supplies per-parameter
        descriptions. Type annotations drive the JSON Schema; parameters typed as
        ``X | None`` (or ``Optional[X]``) become optional in the schema.

        Example::

            @Tool.from_function  # use as a decorator
            def read_file(path: str) -> str:
                \"""Read a file from disk.

                Args:
                    path: Absolute path to the file.
                \"""
                with open(path) as f:
                    return f.read()
        """
        description, arg_descriptions = _parse_docstring(inspect.getdoc(func))

        # Build a temporary Pydantic model to generate the JSON Schema for the parameters.
        annotations = {
            name: (param.annotation if param.annotation is not inspect.Parameter.empty else str)
            for name, param in inspect.signature(func).parameters.items()
        }
        func_name = getattr(func, "__name__", type(func).__name__)
        temp_model = type(func_name, (BaseModel,), {"__annotations__": annotations})
        schema: dict[str, Any] = temp_model.model_json_schema()

        # Inject parameter descriptions; collapse Optional[X] (anyOf [X, null]) → X.
        required: list[str] = schema.get("required", [])
        for param_name, prop in schema.get("properties", {}).items():
            if "anyOf" in prop:
                types = {t.get("type", "string") for t in prop["anyOf"]}
                if "null" in types:
                    required = [r for r in required if r != param_name]
                    types.discard("null")
                prop = {"type": next(iter(types))}
            prop["description"] = arg_descriptions.get(param_name, "")
            schema["properties"][param_name] = prop
        if "required" in schema:
            schema["required"] = required

        # Wrap so the handler accepts a single dict (AgentRunner's calling convention)
        # while the user writes a normal keyword-argument function signature.
        def handler(args: dict[str, Any]) -> Any:
            return func(**args)

        return cls(name=func_name, description=description, parameters=schema, handler=handler)


# ---------------------------------------------------------------------------
# Provider response
# ---------------------------------------------------------------------------

@dataclass
class CompletionResponse:
    message: Message
    stop_reason: str  # "end_turn", "tool_use", "max_tokens", etc.
    usage: dict[str, int] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# State transition (result of an agent calling the transition tool)
# ---------------------------------------------------------------------------

@dataclass
class TransitionCall:
    to_state: str
    message: str = ""
    context_updates: dict[str, Any] = field(default_factory=dict)

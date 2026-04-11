import inspect
import re
from collections.abc import Callable
from typing import Annotated, Any, overload

from pydantic import (
    BaseModel,
    Field,
    PlainSerializer,
)

from smagentic.magic import NamedMagicModel
from smagentic.permissions import Permission, ToolKind
from smagentic.util import get_fqn, import_from_module


def _parse_docstring(doc: str | None) -> tuple[str, dict[str, str]]:
    """Parse a Google-style docstring into (description, {param_name: description}).

    Starts collecting args at 'Args:'; stops collecting args at 'Returns:', 'Yields:', or 'Raises:'.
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
            if len(parts) == 2 and parts[0] and not parts[0].startswith(" "):
                last_arg = parts[0].strip()
                arg_descriptions[last_arg] = parts[1].strip()
            elif last_arg:
                arg_descriptions[last_arg] += " " + stripped
        else:
            description_lines.append(stripped)

    return "\n".join(description_lines).strip(), arg_descriptions


type ToolFn = Callable[..., Any]


class Tool(NamedMagicModel):
    description: str
    parameters: dict[str, Any]  # JSON Schema object
    kind: ToolKind = Field(default=ToolKind.Other)
    handler: Annotated[str | ToolFn, PlainSerializer(get_fqn)]
    return_to_workflow: bool = Field(default=False)
    permissions: list[Permission] = Field(default_factory=list)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.get_callable()(*args, **kwargs)

    def get_formatted_permissions(self, **kwargs: Any) -> list[Permission]:
        return [p.format(**kwargs) for p in self.permissions]

    def get_callable(self) -> ToolFn:
        if isinstance(self.handler, str):
            return import_from_module(self.handler)
        return self.handler

    @classmethod
    def from_function(
        cls,
        func: ToolFn,
        name: str = "",
        return_to_workflow: bool = False,
        changes_toolset: bool = False,
    ) -> Tool:
        """Build a Tool from a Python function using its signature and docstring. Supports Google-style docstrings.
        Args:
            func: Tool callable
            name: Optional name to use instead of any name inferred from func
            return_to_workflow: Flag to exit to the current workflow execution instead of continuing the agent loop
        """
        description, arg_descriptions = _parse_docstring(inspect.getdoc(func))

        sig = inspect.signature(func)

        # Build a temporary Pydantic model to generate the JSON Schema for the parameters.
        annotations = {
            name: (param.annotation if param.annotation is not inspect.Parameter.empty else str)
            for name, param in sig.parameters.items()
        }
        func_name = name or getattr(func, "__name__", "")
        if not func_name:
            raise ValueError("Cannot infer tool name for callable")
        temp_model = type(func_name, (BaseModel,), {"__annotations__": annotations})
        schema: dict[str, Any] = temp_model.model_json_schema()

        # Determine required params from actual function signature (has no default = required).
        required: list[str] = [
            p.name for p in sig.parameters.values() if p.default is inspect.Parameter.empty
        ]

        # Inject parameter descriptions; collapse anyOf [X, null] → X for cleaner schema.
        for param_name, prop in schema.get("properties", {}).items():
            if "anyOf" in prop:
                types = {t.get("type", "string") for t in prop["anyOf"]}
                types.discard("null")
                prop = {"type": next(iter(types))}
            prop["description"] = arg_descriptions.get(param_name, "")
            schema["properties"][param_name] = prop
        schema["required"] = required

        return cls(
            name=func_name,
            description=description,
            parameters=schema,
            handler=func,
            return_to_workflow=return_to_workflow,
            permissions=getattr(func, "__permissions__", []),
        )


@overload
def tool(f: ToolFn, name: str = "", return_to_workflow: bool = False) -> Tool: ...


@overload
def tool(name: str = "", return_to_workflow: bool = False) -> Callable[[ToolFn], Tool]: ...


def tool(
    f: ToolFn | None = None, *, name: str = "", return_to_workflow: bool = False
) -> Tool | Callable[[ToolFn], Tool]:
    """Convenience wrapper for Tool.from_function which allows attributes to be set within the decorator."""
    if f:
        return Tool.from_function(f, name=name, return_to_workflow=return_to_workflow)

    def wrapper(ff: ToolFn) -> Tool:
        return Tool.from_function(ff, name=name, return_to_workflow=return_to_workflow)

    return wrapper


def with_permission[T: Tool | ToolFn](permission: Permission) -> Callable[[T], T]:
    """Add a permission to a given tool."""

    def wrapper(target: T) -> T:
        if isinstance(target, Tool):
            target.permissions.append(permission)
        else:
            permission_list = getattr(target, "__permissions__", [])
            permission_list.append(permission)
            setattr(target, "__permissions__", permission_list)  # noqa: B010
        return target

    return wrapper

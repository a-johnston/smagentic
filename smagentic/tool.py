import asyncio
import re
from collections.abc import Callable
from inspect import Parameter, getdoc, iscoroutinefunction, signature
from typing import Annotated, Any, Self, cast, overload

from pydantic import (
    BaseModel,
    Field,
    PlainSerializer,
)

from smagentic.magic import NamedMagicModel
from smagentic.permissions import (
    Permission,
    PermissionKind,
    PermissionRequest,
    Rule,
    request_permission,
)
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


class ToolPermissionException(Exception):
    """The requested permissions were denied."""

    def __init__(self, *permissions: PermissionRequest):
        self.permissions = permissions


class Tool(NamedMagicModel):
    description: str
    parameters: dict[str, Any]  # JSON Schema object
    handler: Annotated[str | ToolFn, PlainSerializer(get_fqn)]
    return_to_workflow: bool = Field(default=False)
    permissions: list[PermissionRequest] = Field(default_factory=list)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.get_callable()(*args, **kwargs)

    async def check_permissions_and_call(
        self, *args: Any, threaded_sync_calls: bool = False, **kwargs: Any
    ) -> Any:
        if rejected := await self.check_permissions(**kwargs):
            raise ToolPermissionException(*rejected)
        handler = self.get_callable()
        if iscoroutinefunction(handler):
            return await handler(*args, **kwargs)
        elif threaded_sync_calls:
            return await asyncio.to_thread(handler, *args, **kwargs)
        return handler(*args, **kwargs)

    async def check_permissions(self, **kwargs: Any) -> list[PermissionRequest]:
        """Checks any permissions tagged onto the tool and returns a list of rejected permissions."""
        permissions = self.get_formatted_permissions(**kwargs)
        results = await asyncio.gather(*map(request_permission, permissions))
        return [p for p, r in zip(permissions, results, strict=True) if not r]

    def get_formatted_permissions(self, **kwargs: Any) -> list[PermissionRequest]:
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
        description, arg_descriptions = _parse_docstring(getdoc(func))

        params = signature(func).parameters

        # Build a temporary Pydantic model to generate the JSON Schema for the parameters.
        annotations = {
            name: (param.annotation if param.annotation is not Parameter.empty else str)
            for name, param in params.items()
        }
        func_name = name or getattr(func, "__name__", "")
        if not func_name:
            raise ValueError("Cannot infer tool name for callable")
        temp_model = type(func_name, (BaseModel,), {"__annotations__": annotations})
        schema: dict[str, Any] = temp_model.model_json_schema()

        # Determine required params from actual function signature (has no default = required).
        required: list[str] = [p.name for p in params.values() if p.default is Parameter.empty]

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


class with_permission[T: Tool | ToolFn]:
    """Decorator/builder for attaching permission requests to tools."""

    def __init__(self, title: str, *rules: Rule):
        self._request = PermissionRequest(title=title, permission=Permission.from_rules(*rules))

    def kind(self, kind: PermissionKind) -> Self:
        self._request.kind(kind)
        return self

    def path(self, path: str) -> Self:
        self._request.path(path)
        return self

    def command(self, command: str) -> Self:
        self._request.command(command)
        return self

    def __call__(self, target: T) -> T:
        if isinstance(target, Tool):
            target.permissions.append(self._request)
        else:
            permission_list = cast(list[PermissionRequest], getattr(target, "__permissions__", []))
            permission_list.append(self._request)
            target.__permissions__ = permission_list
        return target

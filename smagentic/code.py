import inspect
import logging
from collections.abc import Callable
from typing import Any

import pydantic_monty

from smagentic.tool import Tool

log = logging.getLogger(__name__)

# JSON Schema type to Python type annotation string
_TYPE_MAP: dict[str, str] = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list",
    "object": "dict",
}


def _stub_for_tool(t: Tool) -> str:
    """Generate a Python function stub from a Tool's JSON Schema parameters."""
    props = t.parameters.get("properties", {})
    required = set(t.parameters.get("required", []))

    params: list[str] = []
    for name, schema in props.items():
        py_type = _TYPE_MAP.get(schema.get("type", ""), "str")
        if name in required:
            params.append(f"{name}: {py_type}")
        else:
            params.append(f"{name}: {py_type} | None = None")

    sig = ", ".join(params)
    lines = [f"def {t.name}({sig}) -> str:"]

    if t.description:
        escaped = t.description.replace('"""', r"\"\"\"")
        lines.append(f'    """{escaped}"""')

    lines.append("    raise NotImplementedError()")
    return "\n".join(lines)


def generate_stubs(tools: list[Tool]) -> str:
    """Convert a list of Tools into Python type stub text for Monty's type checker."""
    return "\n\n".join(_stub_for_tool(t) for t in tools) + "\n"


def _wrap_tool_handler(t: Tool) -> Callable[..., Any]:
    """Wrap a Tool handler into a callable for the start/resume loop.

    Maps positional args to parameter names and handles sync/async dispatch.
    """
    param_names = list(t.parameters.get("properties", {}).keys())
    handler = t.get_callable()

    async def wrapper(*args: Any, **kwargs: Any) -> str:
        # Map positional args to parameter names
        merged = dict(zip(param_names, args, strict=False))
        merged.update(kwargs)
        try:
            if inspect.iscoroutinefunction(handler):
                result = await handler(**merged)
            else:
                result = handler(**merged)
            return str(result) if result is not None else ""
        except Exception as exc:
            return f"Error: {exc}"

    return wrapper


def make_code_tool(tools: list[Tool]) -> Tool:
    """Create a run_code Tool that executes Python in a Monty sandbox with access to the given tools.

    Tools with return_to_workflow=True are excluded.
    """
    usable_tools = [t for t in tools if not t.return_to_workflow]
    stubs = generate_stubs(usable_tools) if usable_tools else ""
    tool_handlers = {t.name: _wrap_tool_handler(t) for t in usable_tools}

    async def run_code(code: str, goal: str) -> str:
        """Execute Python code in a sandboxed interpreter with access to available tools.

        Args:
            code: Python source code to execute.
            goal: Brief description of what the code aims to accomplish.
        """
        log.info("run_code goal=%r", goal)

        stdout_parts: list[str] = []

        def capture_print(stream: str, text: str) -> None:
            stdout_parts.append(text)

        try:
            monty = pydantic_monty.Monty(
                code,
                type_check=bool(stubs),
                type_check_stubs=stubs or None,
            )
        except pydantic_monty.MontyTypingError as exc:
            return f"Type check error:\n{exc}"

        try:
            result = monty.start(print_callback=capture_print)

            while isinstance(result, pydantic_monty.FunctionSnapshot):
                handler = tool_handlers.get(result.function_name)
                if handler is None:
                    result = result.resume(
                        exception=NameError(f"Unknown tool: {result.function_name!r}")
                    )
                else:
                    return_value = await handler(*result.args, **dict(result.kwargs))
                    result = result.resume(return_value=return_value)

        except pydantic_monty.MontyRuntimeError as exc:
            output = f"Runtime error:\n{exc}"
        else:
            assert isinstance(result, pydantic_monty.MontyComplete)
            output = str(result.output) if result.output is not None else ""

        stdout = "".join(stdout_parts)
        if stdout and output:
            return f"stdout:\n{stdout}\nresult:\n{output}"
        elif stdout:
            return f"stdout:\n{stdout}"
        return output

    return Tool.from_function(run_code)

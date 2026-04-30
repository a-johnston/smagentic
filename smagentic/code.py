import inspect
import logging
from collections.abc import Iterable
from typing import Any, cast

import pydantic_monty

from smagentic.tool import Tool, tool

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


def _schema_to_type(schema: dict[str, Any]) -> str:
    """Convert a JSON Schema property to a Python type annotation string."""
    base = _TYPE_MAP.get(schema.get("type", ""), "str")
    if base == "list" and "items" in schema:
        inner = _schema_to_type(schema["items"])
        return f"list[{inner}]"
    if base == "dict" and "additionalProperties" in schema:
        value = _schema_to_type(schema["additionalProperties"])
        return f"dict[str, {value}]"
    return base


def _stub_for_tool(t: Tool) -> str:
    props = t.parameters.get("properties", {})
    required = set(t.parameters.get("required", []))

    params: list[str] = []
    for name, schema in props.items():
        py_type = _schema_to_type(schema)
        if name in required:
            params.append(f"{name}: {py_type}")
        else:
            params.append(f"{name}: {py_type} | None = None")

    sig = ", ".join(params)
    lines = [f"def {t.name}({sig}) -> str:"]

    if t.description:
        escaped = t.description.replace('"""', r"\"\"\"")
        lines.append(f'    """{escaped}"""')

    lines.append("    ...")
    return "\n".join(lines)


def generate_stubs(tools: Iterable[Tool]) -> str:
    return "\n\n".join(_stub_for_tool(t) for t in tools) + "\n"


def make_code_tool(tools: list[Tool]) -> Tool:
    """Create a run_code Tool that executes Python in a Monty sandbox with access to the given tools.

    Tools with return_to_workflow=True are excluded.
    """
    usable_tools = {t.name: t for t in tools if not t.return_to_workflow}
    stubs = generate_stubs(usable_tools.values()) if usable_tools else ""

    async def _call_tool(snapshot: pydantic_monty.FunctionSnapshot) -> Any:
        if tool := usable_tools.get(snapshot.function_name):
            try:
                handler = tool.get_callable()
                if inspect.iscoroutinefunction(handler):
                    return_value = await handler(*snapshot.args, **snapshot.kwargs)
                else:
                    return_value = handler(*snapshot.args, **snapshot.kwargs)
                return snapshot.resume({"return_value": return_value})
            except BaseException as exc:
                return snapshot.resume({"exception": cast(Exception, exc)})
        else:
            err = NameError(f"Unknown tool: {snapshot.function_name!r}")
            return snapshot.resume({"exception": err})

    @tool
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
                result = await _call_tool(result)

        except pydantic_monty.MontyRuntimeError as exc:
            output = f"Runtime error:\n{exc}"
        else:
            output = str(result.output) if result.output is not None else ""  # ty:ignore[unresolved-attribute]

        stdout = "".join(stdout_parts)
        if stdout and output:
            return f"stdout:\n{stdout}\nresult:\n{output}"
        elif stdout:
            return f"stdout:\n{stdout}"
        return output

    return run_code

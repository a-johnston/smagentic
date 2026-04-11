from smagentic.tool import Tool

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

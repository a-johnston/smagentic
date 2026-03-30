import fnmatch

from pydantic import Field

from smagentic.magic import NamedMagicModel
from smagentic.tool import Tool


class Toolbox(NamedMagicModel):
    description: str = Field(default="")
    tools: list[Tool] = Field(default_factory=list)
    default_open: bool = Field(default=False)


def _make_toolbox_tools(toolboxes: list[Toolbox], open_set: set[str]) -> list[Tool]:
    """Create open_toolboxes and close_toolboxes management tools.

    Both tools are closures over open_set so they mutate it in place when called.
    Docstrings are generated dynamically from the current open/closed state.
    """
    closed_listing = "\n".join(
        f"  - {tb.name}: {tb.description}" for tb in toolboxes if tb.name not in open_set
    )
    open_listing = "\n".join(
        f"  - {tb.name}: {tb.description}" for tb in toolboxes if tb.name in open_set
    )

    async def open_toolboxes(names: list[str]) -> str:
        matched = [
            tb.name
            for tb in toolboxes
            if tb.name not in open_set and any(fnmatch.fnmatch(tb.name, p) for p in names)
        ]
        open_set.update(matched)
        return f"Opened: {matched}" if matched else "No matching closed toolboxes"

    open_toolboxes.__doc__ = f"""Open toolboxes by name or glob pattern.

Currently closed toolboxes:
{closed_listing or "  (none)"}

Args:
    names: List of toolbox names or glob patterns to open.
Returns:
    Confirmation of opened toolboxes.
"""

    async def close_toolboxes(names: list[str]) -> str:
        matched = [
            tb.name
            for tb in toolboxes
            if tb.name in open_set and any(fnmatch.fnmatch(tb.name, p) for p in names)
        ]
        for name in matched:
            open_set.discard(name)
        return f"Closed: {matched}" if matched else "No matching open toolboxes"

    close_toolboxes.__doc__ = f"""Close toolboxes by name or glob pattern.

Currently open toolboxes:
{open_listing or "  (none)"}

Args:
    names: List of toolbox names or glob patterns to close.
Returns:
    Confirmation of closed toolboxes.
"""

    return [
        Tool.from_function(open_toolboxes),
        Tool.from_function(close_toolboxes),
    ]

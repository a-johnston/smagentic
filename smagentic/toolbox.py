from abc import abstractmethod
from collections.abc import Awaitable, Callable
from fnmatch import fnmatch

from pydantic import Field

from smagentic.magic import NamedMagicModel
from smagentic.tool import Tool
from smagentic.util import partition


class Toolbox(NamedMagicModel, abstract=True, default="common"):
    description: str = Field(default="")
    default_open: bool = Field(default=False)

    @abstractmethod
    async def get_tools(self) -> list[Tool]:
        """Return all tools for this toolbox"""
        raise NotImplementedError


class CommonToolbox(Toolbox):
    tools: list[Tool] = Field(default_factory=list)

    async def get_tools(self) -> list[Tool]:
        return self.tools


def _make_toolbox_tools(toolboxes: list[Toolbox], open_set: set[str]) -> list[Tool]:
    """Create open_toolboxes and close_toolboxes management tools.

    Both tools are closures over open_set so they mutate it in place when called.
    Docstrings are generated dynamically from the current open/closed state.
    """

    opened, closed = partition(toolboxes, lambda toolbox: toolbox.name in open_set)

    def format_list(toolboxes: list[Toolbox]) -> str:
        return "\n".join(f"  - {tb.name}: {tb.description}" for tb in toolboxes) or "  (none)"

    def format_docstring[**P, T](f: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        f.__doc__ = (f.__doc__ or "").format(opened=format_list(opened), closed=format_list(closed))
        return f

    @format_docstring
    async def open_toolboxes(names: list[str]) -> str:
        """Open toolboxes by name or glob pattern.

        Currently closed toolboxes:
        {closed}

        Args:
            names: List of toolbox names or glob patterns to open.
        Returns:
            Confirmation of opened toolboxes.
        """
        matched = [
            tb.name
            for tb in toolboxes
            if tb.name not in open_set and any(fnmatch(tb.name, p) for p in names)
        ]
        open_set.update(matched)
        return f"Opened: {matched}" if matched else "No matching closed toolboxes"

    @format_docstring
    async def close_toolboxes(names: list[str]) -> str:
        """Close toolboxes by name or glob pattern.

        Currently open toolboxes:
        {opened}

        Args:
            names: List of toolbox names or glob patterns to close.
        Returns:
            Confirmation of closed toolboxes.
        """
        matched = [
            tb.name
            for tb in toolboxes
            if tb.name in open_set and any(fnmatch(tb.name, p) for p in names)
        ]
        for name in matched:
            open_set.discard(name)
        return f"Closed: {matched}" if matched else "No matching open toolboxes"

    return [
        Tool.from_function(open_toolboxes),
        Tool.from_function(close_toolboxes),
    ]

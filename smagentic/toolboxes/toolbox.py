import inspect
from abc import abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from fnmatch import fnmatch

from pydantic import Field

from smagentic.magic import NamedMagicModel
from smagentic.tool import Tool, tool
from smagentic.util import partition


class Toolbox(NamedMagicModel, abstract=True, default="common"):
    description: str = Field(default="")
    default_open: bool = Field(default=False)

    async def close(self) -> None:
        pass

    @abstractmethod
    async def get_tools(self) -> list[Tool]:
        """Return all tools for this toolbox"""
        raise NotImplementedError


class CommonToolbox(Toolbox):
    tools: list[Tool] = Field(default_factory=list)

    async def get_tools(self) -> list[Tool]:
        return self.tools


type UpdateFn = Callable[[], None | Awaitable[None]]


async def get_toolbox_tools(
    toolboxes: list[Toolbox],
    open_set: set[str],
    on_update: UpdateFn | None = None,
) -> list[Tool]:
    """Return tools from open toolboxes plus management tools (open/close)."""
    opened_tools = [t for tb in toolboxes if tb.name in open_set for t in await tb.get_tools()]
    management_tools = [x for x in make_toolbox_tools(toolboxes, open_set, on_update=on_update)]
    return opened_tools + management_tools


def _match(toolboxes: list[Toolbox], names: list[str]) -> set[str]:
    return {tb.name for tb in toolboxes if any(fnmatch(tb.name, p) for p in names)}


def make_toolbox_tools(
    toolboxes: list[Toolbox],
    open_set: set[str],
    on_update: UpdateFn | None = None,
) -> Iterable[Tool]:
    """Given a list of toolboxes and a set of currently open toolboxes, generates an open_toolboxes
    tool if there are any to open and a close_toolboxes tool if there are any to close. Optionally
    accepts an on_update callable to invoke when open_set changes.

    Both tools capture open_set and mutate it when called.
    """

    opened, closed = partition(toolboxes, lambda toolbox: toolbox.name in open_set)

    def format_list(toolboxes: list[Toolbox]) -> str:
        return "\n".join(f"  - {tb.name}: {tb.description}" for tb in toolboxes) or "  (none)"

    def format_docstring[**P, T](f: Callable[P, Awaitable[T]]) -> Callable[P, Awaitable[T]]:
        f.__doc__ = (f.__doc__ or "").format(opened=format_list(opened), closed=format_list(closed))
        return f

    async def maybe_call_update():
        if on_update:
            if inspect.iscoroutinefunction(on_update):
                await on_update()
            else:
                on_update()

    @tool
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
        matched = [name for name in _match(toolboxes, names) if name not in open_set]
        open_set.update(matched)
        if matched:
            await maybe_call_update()

        return f"Opened: {matched}" if matched else "No matching closed toolboxes"

    @tool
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
        matched = [name for name in _match(toolboxes, names) if name in open_set]
        open_set.difference_update(matched)
        if matched:
            await maybe_call_update()
        return f"Closed: {matched}" if matched else "No matching open toolboxes"

    if closed:
        yield open_toolboxes
    if opened:
        yield close_toolboxes

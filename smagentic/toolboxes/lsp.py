import logging
from typing import Any

from smagentic.tool import Tool
from smagentic.toolboxes.toolbox import Toolbox

log = logging.getLogger(__name__)


class LspToolbox(Toolbox):
    """Toolbox providing LSP-based code navigation via multilspy."""

    language: str
    repository_root: str

    _server: Any = None
    _started: bool = False

    async def connect(self) -> None:
        if self._server is not None:
            return

        from multilspy import LanguageServer
        from multilspy.multilspy_config import MultilspyConfig
        from multilspy.multilspy_logger import MultilspyLogger

        config = MultilspyConfig.from_dict({"code_language": self.language})
        logger = MultilspyLogger()
        self._server = LanguageServer.create(config, logger, self.repository_root)
        self._cm = self._server.start_server()
        await self._cm.__aenter__()
        self._started = True
        log.info("LSP toolbox '%s' connected (%s)", self.name, self.language)

    async def close(self) -> None:
        if self._started:
            await self._cm.__aexit__(None, None, None)
            self._started = False
        self._server = None
        log.info("LSP toolbox '%s' closed", self.name)

    async def get_tools(self) -> list[Tool]:
        await self.connect()
        return [
            _make_find_definition(self),
            _make_find_references(self),
            _make_document_symbols(self),
            _make_hover_info(self),
            _make_workspace_symbols(self),
        ]


def _relative_path(toolbox: LspToolbox, path: str) -> str:
    """Convert an absolute path to a path relative to the repository root."""
    from pathlib import Path

    abs_path = Path(path).resolve()
    root = Path(toolbox.repository_root).resolve()
    try:
        return str(abs_path.relative_to(root))
    except ValueError:
        return path


def _format_location(loc: dict) -> str:
    path = loc.get("relativePath") or loc.get("uri", "?")
    r = loc.get("range", {})
    start = r.get("start", {})
    line = start.get("line", 0) + 1
    col = start.get("character", 0) + 1
    return f"{path}:{line}:{col}"


def _format_symbol(sym: dict) -> str:
    name = sym.get("name", "?")
    kind = sym.get("kind", "")
    detail = sym.get("detail", "")
    container = sym.get("containerName", "")
    loc = sym.get("location")
    parts = [f"{name} ({kind})"]
    if detail:
        parts.append(f"  {detail}")
    if container:
        parts.append(f"  in {container}")
    if loc:
        parts.append(f"  at {_format_location(loc)}")
    return "\n".join(parts)


def _make_find_definition(toolbox: LspToolbox) -> Tool:
    async def find_definition(file: str, line: int, column: int) -> str:
        """Find the definition of the symbol at the given position.

        Args:
            file: Path to the file (absolute or relative to project root).
            line: 1-based line number.
            column: 1-based column number.
        """
        rel = _relative_path(toolbox, file)
        try:
            with toolbox._server.open_file(rel):
                locations = await toolbox._server.request_definition(rel, line - 1, column - 1)
        except Exception as exc:
            log.debug("find_definition failed: %s", exc)
            return "No definition found."
        if not locations:
            return "No definition found."
        return "\n".join(_format_location(loc) for loc in locations)

    return Tool.from_function(find_definition)


def _make_find_references(toolbox: LspToolbox) -> Tool:
    async def find_references(file: str, line: int, column: int) -> str:
        """Find all references to the symbol at the given position.

        Args:
            file: Path to the file (absolute or relative to project root).
            line: 1-based line number.
            column: 1-based column number.
        """
        rel = _relative_path(toolbox, file)
        with toolbox._server.open_file(rel):
            locations = await toolbox._server.request_references(rel, line - 1, column - 1)
        if not locations:
            return "No references found."
        return "\n".join(_format_location(loc) for loc in locations)

    return Tool.from_function(find_references)


def _make_document_symbols(toolbox: LspToolbox) -> Tool:
    async def document_symbols(file: str) -> str:
        """List all symbols (functions, classes, variables) in a file.

        Args:
            file: Path to the file (absolute or relative to project root).
        """
        rel = _relative_path(toolbox, file)
        with toolbox._server.open_file(rel):
            symbols, _ = await toolbox._server.request_document_symbols(rel)
        if not symbols:
            return "No symbols found."
        return "\n\n".join(_format_symbol(sym) for sym in symbols)

    return Tool.from_function(document_symbols)


def _make_hover_info(toolbox: LspToolbox) -> Tool:
    async def hover_info(file: str, line: int, column: int) -> str:
        """Get type information and documentation for the symbol at the given position.

        Args:
            file: Path to the file (absolute or relative to project root).
            line: 1-based line number.
            column: 1-based column number.
        """
        rel = _relative_path(toolbox, file)
        with toolbox._server.open_file(rel):
            hover = await toolbox._server.request_hover(rel, line - 1, column - 1)
        if hover is None:
            return "No hover information available."
        contents = hover.get("contents", "")
        if isinstance(contents, dict):
            return contents.get("value", str(contents))
        if isinstance(contents, list):
            parts = []
            for item in contents:
                if isinstance(item, dict):
                    parts.append(item.get("value", str(item)))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(contents)

    return Tool.from_function(hover_info)


def _make_workspace_symbols(toolbox: LspToolbox) -> Tool:
    async def workspace_symbols(query: str) -> str:
        """Search for symbols across the entire project by name.

        Args:
            query: Symbol name or partial name to search for.
        """
        symbols = await toolbox._server.request_workspace_symbol(query)
        if not symbols:
            return "No symbols found."
        return "\n\n".join(_format_symbol(sym) for sym in symbols)

    return Tool.from_function(workspace_symbols)

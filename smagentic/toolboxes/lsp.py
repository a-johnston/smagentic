import logging
from typing import Any

from smagentic._optional import require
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
        require("multilspy", "lsp")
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
            Tool.from_function(self.find_definition),
            Tool.from_function(self.find_references),
            Tool.from_function(self.document_symbols),
            Tool.from_function(self.hover_info),
            Tool.from_function(self.workspace_symbols),
        ]

    def _relative_path(self, path: str) -> str:
        """Resolve a path and convert it to be relative to the repository root."""
        from pathlib import Path

        from smagentic.context import resolve_path

        abs_path = Path(resolve_path(path)).resolve()
        root = Path(self.repository_root).resolve()
        try:
            return str(abs_path.relative_to(root))
        except ValueError:
            return path

    async def find_definition(self, file: str, line: int, column: int) -> str:
        """Find the definition of the symbol at the given position.

        Args:
            file: Absolute path to the file.
            line: 1-based line number.
            column: 1-based column number.
        """
        rel = self._relative_path(file)
        try:
            with self._server.open_file(rel):
                locations = await self._server.request_definition(rel, line - 1, column - 1)
        except Exception as exc:
            log.debug("find_definition failed: %s", exc)
            return "No definition found."
        if not locations:
            return "No definition found."
        return "\n".join(_format_location(loc) for loc in locations)

    async def find_references(self, file: str, line: int, column: int) -> str:
        """Find all references to the symbol at the given position.

        Args:
            file: Absolute path to the file.
            line: 1-based line number.
            column: 1-based column number.
        """
        rel = self._relative_path(file)
        with self._server.open_file(rel):
            locations = await self._server.request_references(rel, line - 1, column - 1)
        if not locations:
            return "No references found."
        return "\n".join(_format_location(loc) for loc in locations)

    async def document_symbols(self, file: str) -> str:
        """List all symbols (functions, classes, variables) in a file.

        Args:
            file: Absolute path to the file.
        """
        rel = self._relative_path(file)
        with self._server.open_file(rel):
            symbols, _ = await self._server.request_document_symbols(rel)
        if not symbols:
            return "No symbols found."
        return "\n\n".join(_format_symbol(sym) for sym in symbols)

    async def hover_info(self, file: str, line: int, column: int) -> str:
        """Get type information and documentation for the symbol at the given position.

        Args:
            file: Absolute path to the file.
            line: 1-based line number.
            column: 1-based column number.
        """
        rel = self._relative_path(file)
        with self._server.open_file(rel):
            hover = await self._server.request_hover(rel, line - 1, column - 1)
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

    async def workspace_symbols(self, query: str) -> str:
        """Search for symbols across the entire project by name.

        Args:
            query: Symbol name or partial name to search for.
        """
        symbols = await self._server.request_workspace_symbol(query)
        if not symbols:
            return "No symbols found."
        return "\n\n".join(_format_symbol(sym) for sym in symbols)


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

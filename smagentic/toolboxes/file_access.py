from pathlib import Path

from smagentic.context import resolve_path
from smagentic.permissions import PermissionKind
from smagentic.tool import tool, with_permission
from smagentic.toolboxes.toolbox import CommonToolbox


def read_text(path: str, line: int | None = None, limit: int | None = None) -> str:
    """Read text from a file, optionally slicing by line number and count."""
    text = Path(path).read_text()
    if line or limit is not None:
        lines = text.splitlines(keepends=True)
        start = max(0, (line or 1) - 1)
        end = (start + limit) if limit is not None else len(lines)
        text = "".join(lines[start:end])
    return text


def write_text(path: str, content: str) -> None:
    """Write text to a file, creating parent directories as needed."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)


@tool
@with_permission("Read file").kind(PermissionKind.Read).path("{path}")
def read_file_text(path: str) -> str:
    """Read the text contents of a file.

    Args:
        path: Path to the file to read.
    """
    return read_text(resolve_path(path))


@tool
@with_permission("Write file").kind(PermissionKind.Edit).path("{path}")
def write_file_text(path: str, content: str) -> str:
    """Write text content to a file, creating it if it doesn't exist.

    Args:
        path: Path to the file to write.
        content: Text content to write.
    """
    resolved = resolve_path(path)
    write_text(resolved, content)
    return f"Wrote {len(content)} chars to {resolved}"


@tool
@with_permission("Delete file").kind(PermissionKind.Delete).path("{path}")
def delete_file(path: str) -> str:
    """Delete a file.

    Args:
        path: Path to the file to delete.
    """
    resolved = resolve_path(path)
    Path(resolved).unlink()
    return f"Deleted {resolved}"


@tool
@with_permission("Move file").kind(PermissionKind.Move).path("{source}").path("{dest}")
def move_file(source: str, dest: str) -> str:
    """Move or rename a file.

    Args:
        source: Current path of the file.
        dest: New path for the file.
    """
    resolved_source = resolve_path(source)
    resolved_dest = resolve_path(dest)
    Path(resolved_source).rename(resolved_dest)
    return f"Moved {resolved_source} -> {resolved_dest}"


@tool
@with_permission("List directory").kind(PermissionKind.Read).path("{path}")
def list_directory(path: str) -> list[str]:
    """List the contents of a directory.

    Args:
        path: Path to the directory to list.
    """
    return sorted(entry.name for entry in Path(resolve_path(path)).iterdir())


@tool
@with_permission("Create directory").kind(PermissionKind.Edit).path("{path}")
def make_directory(path: str) -> str:
    """Create a directory, including any missing parent directories.

    Args:
        path: Path to the directory to create.
    """
    resolved = resolve_path(path)
    Path(resolved).mkdir(parents=True, exist_ok=True)
    return f"Created {resolved}"


@tool
@with_permission("Search files").kind(PermissionKind.Search).path("{path}")
def glob_files(path: str, pattern: str) -> list[str]:
    """Find files matching a glob pattern within a directory.

    Args:
        path: Root directory to search from.
        pattern: Glob pattern to match against (e.g. '**/*.py').
    """
    return sorted(str(p) for p in Path(resolve_path(path)).glob(pattern))


@tool
@with_permission("Check path").kind(PermissionKind.Read).path("{path}")
def file_info(path: str) -> dict[str, str | int | bool]:
    """Get information about a file or directory.

    Args:
        path: Path to check.
    """
    resolved = resolve_path(path)
    p = Path(resolved)
    if not p.exists():
        return {"exists": False, "path": resolved}
    stat = p.stat()
    return {
        "exists": True,
        "path": resolved,
        "is_file": p.is_file(),
        "is_dir": p.is_dir(),
        "size": stat.st_size,
        "modified": int(stat.st_mtime),
    }


FileAccess = CommonToolbox(
    description="File system operations (read, write, delete, move, list, search)",
    tools=[
        read_file_text,
        write_file_text,
        delete_file,
        move_file,
        list_directory,
        make_directory,
        glob_files,
        file_info,
    ],
)

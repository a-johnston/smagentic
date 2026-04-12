from pathlib import Path

from smagentic.permissions import PathRule, PermissionKind
from smagentic.tool import tool, with_permission
from smagentic.toolboxes.toolbox import CommonToolbox


@tool
@with_permission("Read file", PermissionKind.Read.as_rule(), PathRule(path="{path}"))
def read_file_text(path: str) -> str:
    """Read the text contents of a file.

    Args:
        path: Path to the file to read.
    """
    return Path(path).read_text()


@tool
@with_permission("Write file", PermissionKind.Edit.as_rule(), PathRule(path="{path}"))
def write_file_text(path: str, content: str) -> str:
    """Write text content to a file, creating it if it doesn't exist.

    Args:
        path: Path to the file to write.
        content: Text content to write.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"Wrote {len(content)} chars to {path}"


@tool
@with_permission("Delete file", PermissionKind.Delete.as_rule(), PathRule(path="{path}"))
def delete_file(path: str) -> str:
    """Delete a file.

    Args:
        path: Path to the file to delete.
    """
    Path(path).unlink()
    return f"Deleted {path}"


@tool
@with_permission("Move file", PermissionKind.Move.as_rule(), PathRule(path="{source}"))
def move_file(source: str, destination: str) -> str:
    """Move or rename a file.

    Args:
        source: Current path of the file.
        destination: New path for the file.
    """
    Path(source).rename(destination)
    return f"Moved {source} -> {destination}"


@tool
@with_permission("List directory", PermissionKind.Read.as_rule(), PathRule(path="{path}"))
def list_directory(path: str) -> list[str]:
    """List the contents of a directory.

    Args:
        path: Path to the directory to list.
    """
    return sorted(entry.name for entry in Path(path).iterdir())


@tool
@with_permission("Create directory", PermissionKind.Edit.as_rule(), PathRule(path="{path}"))
def make_directory(path: str) -> str:
    """Create a directory, including any missing parent directories.

    Args:
        path: Path to the directory to create.
    """
    Path(path).mkdir(parents=True, exist_ok=True)
    return f"Created {path}"


@tool
@with_permission("Search files", PermissionKind.Search.as_rule(), PathRule(path="{path}"))
def glob_files(path: str, pattern: str) -> list[str]:
    """Find files matching a glob pattern within a directory.

    Args:
        path: Root directory to search from.
        pattern: Glob pattern to match against (e.g. '**/*.py').
    """
    return sorted(str(p) for p in Path(path).glob(pattern))


@tool
@with_permission("Check path", PermissionKind.Read.as_rule(), PathRule(path="{path}"))
def file_info(path: str) -> dict[str, str | int | bool]:
    """Get information about a file or directory.

    Args:
        path: Path to check.
    """
    p = Path(path)
    if not p.exists():
        return {"exists": False, "path": path}
    stat = p.stat()
    return {
        "exists": True,
        "path": path,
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

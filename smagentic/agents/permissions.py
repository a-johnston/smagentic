from abc import abstractmethod
from fnmatch import fnmatch

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.tool import ToolKind


class Permission(MagicModel, abstract=True):
    allowed: bool

    @abstractmethod
    def matches(self, requested: Permission) -> bool:
        """Check whether this (configured) permission covers the requested permission."""
        raise NotImplementedError


class KindPermission(Permission):
    """Matches any permission that involves the same tool kind."""

    kind: ToolKind

    def matches(self, requested: Permission) -> bool:
        req_kind = getattr(requested, "kind", None)
        return req_kind == self.kind


class PathPermission(Permission):
    """Matches permissions targeting a path under the given glob pattern."""

    path: str
    kind: ToolKind

    def matches(self, requested: Permission) -> bool:
        if not isinstance(requested, PathPermission):
            return False
        if requested.kind != self.kind:
            return False
        return fnmatch(requested.path, self.path)


class ExecutePermission(KindPermission, key="execute"):
    """Matches execute permissions, optionally filtering by command glob pattern."""

    kind: ToolKind = Field(default=ToolKind.Execute)
    command: str = ""

    def matches(self, requested: Permission) -> bool:
        req_kind = getattr(requested, "kind", None)
        if req_kind != self.kind:
            return False
        if self.command:
            if not isinstance(requested, ExecutePermission) or not requested.command:
                return False
            return fnmatch(requested.command, self.command)
        return True


class ReadPermission(KindPermission, key="read"):
    kind: ToolKind = Field(default=ToolKind.Read)


class EditPermission(KindPermission, key="edit"):
    kind: ToolKind = Field(default=ToolKind.Edit)


class DeletePermission(KindPermission, key="delete"):
    kind: ToolKind = Field(default=ToolKind.Delete)


class MovePermission(KindPermission, key="move"):
    kind: ToolKind = Field(default=ToolKind.Move)


class SearchPermission(KindPermission, key="search"):
    kind: ToolKind = Field(default=ToolKind.Search)


class FetchPermission(KindPermission, key="fetch"):
    kind: ToolKind = Field(default=ToolKind.Fetch)


def permission_from_tool_call(
    kind: ToolKind,
    path: str | None = None,
    command: str | None = None,
) -> Permission:
    """Build the most specific permission from tool call data."""
    if path:
        return PathPermission(path=path, kind=kind, allowed=False)
    if kind == ToolKind.Execute:
        return ExecutePermission(command=command or "", allowed=False)
    return KindPermission(kind=kind, allowed=False)


class Permissions(MagicModel):
    permissions: list[Permission] = Field(default_factory=list)

    def test(self, requested: Permission) -> bool | None:
        """Check configured permissions against a requested permission.

        Returns the allowed value of the last configured permission that matches,
        or None if nothing matches.
        """
        for configured in reversed(self.permissions):
            if configured.matches(requested):
                return configured.allowed
        return None

    def add_permission(self, permission: Permission) -> None:
        self.permissions.append(permission)

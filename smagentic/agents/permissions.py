from abc import abstractmethod

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.tool import ToolKind


class PermissionRequest(MagicModel):
    tool_kind: ToolKind


class Permission(MagicModel, abstract=True):
    allowed: bool

    @abstractmethod
    def matches(self, request: PermissionRequest) -> bool:
        raise NotImplementedError


class KindPermission(Permission):
    """Matches permission requests by exact tool kind."""

    kind: ToolKind

    def matches(self, request: PermissionRequest) -> bool:
        return request.tool_kind == self.kind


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


class ExecutePermission(KindPermission, key="execute"):
    kind: ToolKind = Field(default=ToolKind.Execute)


class FetchPermission(KindPermission, key="fetch"):
    kind: ToolKind = Field(default=ToolKind.Fetch)


class Permissions(MagicModel):
    permissions: list[Permission] = Field(default_factory=list)

    def test(self, request: PermissionRequest) -> bool | None:
        """Returns the last matching permission's allowed value, or None if no match."""
        for permission in reversed(self.permissions):
            if permission.matches(request):
                return permission.allowed
        return None

    def add_permission(self, permission: Permission) -> None:
        self.permissions.append(permission)

from abc import abstractmethod
from typing import Any

from pydantic import Field

from smagentic.magic import MagicModel
from smagentic.tool import ToolKind


class PermissionRequest(MagicModel):
    tool_kind: ToolKind


class Permission(MagicModel, abstract=True):
    allowed: bool

    @abstractmethod
    def matches(self, request: Any) -> bool:
        raise NotImplementedError


class ReadPermission(Permission):
    pass


class Permissions(MagicModel):
    permissions: list[Permission] = Field(default_factory=list)

    def test(self, request: Any) -> bool | None:
        """Returns if the given request is allowed or disallowed by the last matching permission.
        If no permissions match, None is returned instead."""
        for permission in reversed(self.permissions):
            if permission.matches(request):
                return permission.allowed
        return None

    def add_permission(self, permission: Permission) -> None:
        self.permissions.append(permission)

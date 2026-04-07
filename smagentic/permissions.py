import asyncio
from abc import abstractmethod
from fnmatch import fnmatch
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel, Field

from smagentic.magic import MagicModel
from smagentic.tool import ToolKind

if TYPE_CHECKING:
    from smagentic.task import PendingTaskStep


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


class PermissionResponse(BaseModel):
    """Response to a permission request."""

    permission: Permission
    allowed: bool
    persist: bool


class PermissionPrompt(BaseModel):
    """A pending permission request.

    Created by request_permission() and stored in AppContext.pending_permissions.
    The future field is non-serialized — it only exists in-process for the current run.
    """

    tool_call_id: str
    title: str
    permission: Permission
    role: str
    task: PendingTaskStep
    future: asyncio.Future[PermissionResponse] | None = Field(default=None, exclude=True)

    model_config: dict[str, Any] = {"arbitrary_types_allowed": True}


def _ensure_prompt_model_built() -> None:
    """Rebuild PermissionPrompt if forward refs haven't been resolved yet."""
    if not PermissionPrompt.__pydantic_complete__:
        from smagentic.task import PendingTaskStep  # noqa: F811

        PermissionPrompt.model_rebuild(_types_namespace={"PendingTaskStep": PendingTaskStep})


async def request_permission(permission: Permission, title: str = "") -> bool:
    """Request permission for a tool operation.

    Checks the task's accumulated permissions first. If no policy matches,
    creates a PermissionPrompt with a future and registers it in AppContext
    for external resolution (API endpoint, CLI, etc).

    Returns True if allowed, False if denied.
    """
    from smagentic.context import get_task_context, require_app_context
    from smagentic.util import uuid_str

    _ensure_prompt_model_built()
    task_ctx = get_task_context()
    policy = task_ctx.task.role_permissions.get(task_ctx.role, Permissions()).test(permission)
    if policy is not None:
        permission.allowed = policy
        return policy

    app_ctx = require_app_context()
    future: asyncio.Future[PermissionResponse] = asyncio.get_running_loop().create_future()
    prompt = PermissionPrompt(
        tool_call_id=uuid_str(),
        title=title,
        permission=permission,
        role=task_ctx.role,
        task=task_ctx.task,
        future=future,
    )
    app_ctx.pending_permissions[prompt.tool_call_id] = prompt
    try:
        response = await future
    finally:
        app_ctx.pending_permissions.pop(prompt.tool_call_id, None)
    response.permission.allowed = response.allowed
    if response.persist:
        task_ctx.task.add_permission(task_ctx.role, response.permission)
    return response.allowed

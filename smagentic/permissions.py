import asyncio
from abc import abstractmethod
from enum import StrEnum
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Self

from pydantic import BaseModel, Field, PrivateAttr

from smagentic.magic import MagicModel
from smagentic.util import uuid_str


class PermissionKind(StrEnum):
    Read = "read"
    Edit = "edit"
    Delete = "delete"
    Move = "move"
    Search = "search"
    Execute = "execute"
    Fetch = "fetch"
    Other = "other"


class Rule(MagicModel, abstract=True):
    @abstractmethod
    def matches(self, requested: Rule) -> bool:
        """Check whether this (configured) permission covers the requested permission."""
        raise NotImplementedError

    def format(self, **kwargs: Any) -> Self:
        return self

    @abstractmethod
    def display(self, scratch_prefix: str = "") -> str:
        """Human-readable display string.

        If *scratch_prefix* is provided, absolute paths under that prefix are
        abbreviated to ``scratch://`` for CLI display.
        """
        raise NotImplementedError


class PermissionKindRule(Rule):
    """Matches any permission that involves the same permission kind."""

    kind: PermissionKind

    def matches(self, requested: Rule) -> bool:
        if not isinstance(requested, PermissionKindRule):
            return False
        return requested.kind == self.kind

    def display(self, scratch_prefix: str = "") -> str:
        return str(self.kind)


def _is_format_string(s: str) -> bool:
    return "{" in s and "}" in s


def _is_valid_path_rule(path: str) -> bool:
    from smagentic.context import SCRATCH_SCHEME

    return _is_format_string(path) or Path(path).is_absolute() or path.startswith(SCRATCH_SCHEME)


class PathRule(Rule):
    """Matches a file path with glob rules.

    Path must be absolute, a ``scratch://`` URI, or a format template.
    """

    path: str

    def model_post_init(self, _context: Any) -> None:
        if not _is_valid_path_rule(self.path):
            raise ValueError(
                f"PathRule path must be absolute, scratch://, or a format template, got: '{self.path}'"
            )

    def matches(self, requested: Rule) -> bool:
        if not isinstance(requested, PathRule):
            return False
        return Path(requested.path).full_match(self.path)

    def format(self, **kwargs: Any) -> Self:
        return self.model_copy(update=dict(path=self.path.format(**kwargs)))

    def display(self, scratch_prefix: str = "") -> str:
        from smagentic.context import display_path

        return display_path(self.path, scratch_prefix) if scratch_prefix else self.path


class CommandRule(Rule):
    """Matches a command with arguments using fnmatch."""

    command: str

    def matches(self, requested: Rule) -> bool:
        if not isinstance(requested, CommandRule) or not requested.command:
            return False
        return fnmatch(requested.command, self.command)

    def format(self, **kwargs: Any) -> Self:
        return self.model_copy(update=dict(command=self.command.format(**kwargs)))

    def display(self, scratch_prefix: str = "") -> str:
        return self.command


class Permission(MagicModel):
    rules: list[Rule] = Field(default_factory=list)

    def format(self, **kwargs: Any) -> Self:
        return type(self)(rules=[rule.format(**kwargs) for rule in self.rules])

    def matches(self, other: Permission) -> bool:
        """Returns true if the rules of this permission match the rules of the given permission by
        index. If two permissions have different numbers of rules, they never match.
        """
        if len(self.rules) != len(other.rules):
            return False
        return all(a.matches(b) for a, b in zip(self.rules, other.rules, strict=True))

    def label(self, allowed: bool) -> LabeledPermission:
        return LabeledPermission(permission=self, allowed=allowed)

    def request(self, title: str) -> PermissionRequest:
        return PermissionRequest(title=title, permission=self)

    @classmethod
    def from_rules(cls, *rules: Rule) -> Self:
        return cls(rules=list(rules))


class PermissionRequest(BaseModel):
    title: str
    permission: Permission = Field(default_factory=Permission)

    async def request(self) -> bool:
        return await request_permission(self)

    def respond(self, allowed: bool, persist: bool) -> PermissionResponse:
        return PermissionResponse(permission=self.permission.label(allowed), persist=persist)

    def format(self, **kwargs: Any) -> PermissionRequest:
        return PermissionRequest(title=self.title, permission=self.permission.format(**kwargs))

    def display(self, scratch_prefix: str = "") -> str:
        """Human-readable summary, e.g. ``Read file read scratch://foo.py``."""
        parts = [self.title]
        for rule in self.permission.rules:
            parts.append(rule.display(scratch_prefix))
        return " ".join(parts)

    def kind(self, kind: PermissionKind) -> Self:
        self.permission.rules.append(PermissionKindRule(kind=kind))
        return self

    def path(self, path: str) -> Self:
        self.permission.rules.append(PathRule(path=path))
        return self

    def command(self, command: str) -> Self:
        self.permission.rules.append(CommandRule(command=command))
        return self


class LabeledPermission(MagicModel):
    permission: Permission
    allowed: bool

    def test(self, permission: Permission) -> bool | None:
        return self.allowed if self.permission.matches(permission) else None


class PermissionResponse(BaseModel):
    permission: LabeledPermission
    persist: bool


class Permissions(MagicModel):
    permissions: list[LabeledPermission] = Field(default_factory=list)

    def test(self, permission: Permission) -> bool | None:
        """Check configured permissions against a requested permission.

        Returns the allowed value of the last configured permission that matches,
        or None if nothing matches.
        """
        for configured in reversed(self.permissions):
            if (allowed := configured.test(permission)) is not None:
                return allowed
        return None

    def add_permission(self, permission: LabeledPermission) -> None:
        self.permissions.append(permission)


class PermissionPrompt(BaseModel):
    """A pending permission request.

    Created by request_permission() and stored in AppContext.pending_permissions.
    The future field is non-serialized — it only exists in-process for the current run.
    """

    task_id: str
    tool_call_id: str
    request: PermissionRequest
    role: str
    _future: asyncio.Future[PermissionResponse] = PrivateAttr()


async def request_permission(request: PermissionRequest) -> bool:
    """Request permission for a tool operation.

    Checks the task's accumulated permissions first. If no policy matches, registers a
    PermissionPrompt on AppContext and awaits its future.

    Returns True if allowed, False if denied.
    """
    from smagentic.context import get_app_context, get_task_context

    task_ctx = get_task_context()
    policy = task_ctx.task.role_permissions.get(task_ctx.role, Permissions())
    if (allowed := policy.test(request.permission)) is not None:
        return allowed

    app_ctx = get_app_context()
    prompt = PermissionPrompt(
        task_id=task_ctx.task.task_id,
        tool_call_id=uuid_str(),
        request=request,
        role=task_ctx.role,
    )
    prompt._future = asyncio.get_running_loop().create_future()
    app_ctx.pending_permissions[prompt.tool_call_id] = prompt
    try:
        response = await prompt._future
    finally:
        app_ctx.pending_permissions.pop(prompt.tool_call_id, None)
    if response.persist:
        task_ctx.task.add_permission(task_ctx.role, response.permission)
    return response.permission.allowed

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

    def as_rule(self) -> PermissionKindRule:
        return PermissionKindRule(kind=self)


class Rule(MagicModel, abstract=True):
    @abstractmethod
    def matches(self, requested: Rule) -> bool:
        """Check whether this (configured) permission covers the requested permission."""
        raise NotImplementedError

    def format(self, **kwargs: Any) -> Self:
        return self


class PermissionKindRule(Rule):
    """Matches any permission that involves the same tool kind."""

    kind: PermissionKind

    def matches(self, requested: Rule) -> bool:
        req_kind = getattr(requested, "kind", None)
        return req_kind == self.kind


class PathRule(Rule):
    """Matches a file path with glob rules."""

    path: str

    def matches(self, requested: Rule) -> bool:
        if not isinstance(requested, PathRule):
            return False
        # TODO: Focus more on how this handles relative paths
        return Path(requested.path).full_match(self.path)

    def format(self, **kwargs: Any) -> Self:
        return self.model_copy(update=dict(path=self.path.format(**kwargs)))


class CommandRule(Rule):
    """Matches a command with arguments using fnmatch."""

    command: str

    def matches(self, requested: Rule) -> bool:
        if not isinstance(requested, CommandRule) or not requested.command:
            return False
        return fnmatch(requested.command, self.command)

    def format(self, **kwargs: Any) -> Self:
        return self.model_copy(update=dict(command=self.command.format(**kwargs)))


class Permission(MagicModel):
    rules: list[Rule] = Field(default_factory=list)

    def format(self, **kwargs: Any) -> Self:
        return type(self)(rules=[rule.format(**kwargs) for rule in self.rules])

    def matches(self, other: Permission) -> bool:
        """Returns true if every rule between both permissions matches at least once."""
        # TODO: Revisit how this works with multiple permissions. For example, if the commands
        # "ls scratch" and "rm scratch/tmp" are allowed by two different rules, &&'ing the two
        # together will still be rejected due to no single rule matching the entire request.
        # Allowing multiple rules to match also means the response for those rules can be
        # ambiguous. Maybe consume rules from the requested permission match and only return
        # a response if no disallowed permissions matched a subset of requested rules while all
        # requested rules matched some allowed permission rule? This sounds better but is also
        # a bit tricky ie an allowed permission should still be able to match against "used up"
        # requested rules, although re-matching those rules won't move the needle towards the
        # entire thing matching.
        all_rules = [*self.rules, *other.rules]
        for other_rule in other.rules:
            for rule in self.rules:
                if rule.matches(other_rule):
                    for to_remove in (rule, other_rule):
                        if to_remove in all_rules:
                            all_rules.remove(to_remove)
        return len(all_rules) == 0

    def label(self, allowed: bool) -> LabeledPermission:
        return LabeledPermission(permission=self, allowed=allowed)

    @classmethod
    def from_rules(cls, *rules: Rule) -> Self:
        return cls(rules=list(rules))


class PermissionRequest(BaseModel):
    title: str
    permission: Permission

    async def request(self) -> bool:
        return await request_permission(self)

    def respond(self, allowed: bool, persist: bool) -> PermissionResponse:
        return PermissionResponse(permission=self.permission.label(allowed), persist=persist)

    def format(self, **kwargs: Any) -> PermissionRequest:
        return PermissionRequest(title=self.title, permission=self.permission.format(**kwargs))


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

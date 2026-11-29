import os
import re
from abc import abstractmethod
from pathlib import Path
from typing import NamedTuple

from pydantic import field_validator
from pydantic_magic import NamedMagicModel

from smagentic.store import ContainerRecord
from smagentic.task import Revision


class ContainerKey(NamedTuple):
    task_id: str
    environment: str
    role: str


class EnvironmentError(RuntimeError):
    """An environment operation failed. The message is meant for the user or the agent."""


class Environment(NamedMagicModel, abstract=True):
    """Where agents run: a project checkout on the host plus provider options.

    Revisions move between containers directly, from one container's clone into another's, so
    agents handing work to each other leave the host checkout alone. Work reaches the host
    checkout only by landing.
    """

    project: Path

    @field_validator("project", mode="after")
    @classmethod
    def _expand_project(cls, value: Path) -> Path:
        """Expand `~` and `$VAR`/`${VAR}`; a variable that is not set is an error."""
        expanded = os.path.expandvars(str(value))
        if unset := re.findall(r"\$\{?(\w+)", expanded):
            raise ValueError(f"project {str(value)!r} uses unset environment variables: {unset}")
        return Path(expanded).expanduser()

    @abstractmethod
    async def acquire(self, key: ContainerKey, harness: str) -> ContainerRecord:
        """Create a container for `key` running `harness`."""

    @abstractmethod
    async def is_alive(self, record: ContainerRecord) -> bool:
        """Whether the recorded container still exists and can be used."""

    @abstractmethod
    def acp_command(self, record: ContainerRecord) -> list[str]:
        """The argv that serves ACP on stdio for the container."""

    @abstractmethod
    async def host_address(self) -> str:
        """An address the containers can reach the host on."""

    @abstractmethod
    async def is_clean(self, record: ContainerRecord) -> bool:
        """Whether the container's working tree has no uncommitted changes."""

    @abstractmethod
    async def resolve(self, record: ContainerRecord, branch: str) -> str:
        """The commit `branch` resolves to in the container. Raises EnvironmentError if missing."""

    @abstractmethod
    async def export(self, record: ContainerRecord, branch: str) -> Revision:
        """Hand off `branch` of the container: the revision naming its current commit, which
        other containers can import (also after this one is released)."""

    @abstractmethod
    async def import_revision(self, record: ContainerRecord, revision: Revision) -> str:
        """Make `revision` (from another container, or a host branch) available in the
        container at exactly its commit; returns the name it appears under there."""

    @abstractmethod
    async def land(self, revision: Revision, onto: str) -> str:
        """Land a container's `revision` onto the host branch `onto`; returns the landed commit."""

    @abstractmethod
    async def release(self, record: ContainerRecord) -> None:
        """Remove the container. Its branches stay importable and landable."""

    @abstractmethod
    async def base(self) -> Revision:
        """The host checkout's current branch and commit (`source="host"`)."""
